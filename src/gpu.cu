// CUDA backend: one GPU thread per console. The emulation core is the same
// source as the CPU build (emu.h), compiled here as device code.
#include <cuda_runtime.h>
#include <cstdio>
#include <cstring>
#include <string>
#include "backend.h"
#include "emu.h"

static thread_local std::string g_gpu_err;
const char* gpu_last_error() { return g_gpu_err.c_str(); }

static bool ok(cudaError_t e, const char* what) {
    if (e == cudaSuccess) return true;
    g_gpu_err = std::string(what) + ": " + cudaGetErrorString(e);
    return false;
}
#define CHECK(call) do { if (!ok((call), #call)) return false; } while (0)

struct Gpu {
    Rom* rom;
    int n;
    size_t pr, cr;
    State* st = nullptr;
    u8* pram = nullptr;
    u8* cram = nullptr;
    // Scratch copies for gather, allocated on first use.
    State* st2 = nullptr;
    u8* pram2 = nullptr;
    u8* cram2 = nullptr;
    // Scratch for inputs and outputs.
    void* io = nullptr;
    size_t io_cap = 0;
};

static const int BLOCK = 128;
static int blocks(int n) { return (n + BLOCK - 1) / BLOCK; }

__device__ __forceinline__ Nes dev_view(State* st, u8* pram, u8* cram, const u8* prg, const u8* chr, const CartInfo* ci, int i) {
    Nes n;
    n.s = &st[i];
    n.prg = prg;
    n.chr = chr;
    n.prg_ram = pram + (size_t)i * ci->prg_ram_size;
    n.chr_ram = cram + (size_t)i * ci->chr_ram_size;
    n.fb = nullptr;
    n.c = ci;
    return n;
}

__global__ void k_step(State* st, u8* pram, u8* cram, const u8* prg, const u8* chr, CartInfo ci, const u32* pads, int frames, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    Nes nes = dev_view(st, pram, cram, prg, chr, &ci, i);
    for (int f = 0; f < frames; f++) nes_frame(nes, pads[(size_t)i * frames + f]);
}

__global__ void k_peek(State* st, u8* pram, u8* cram, const u8* prg, const u8* chr, CartInfo ci, const u16* addrs, int count, u8* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    Nes nes = dev_view(st, pram, cram, prg, chr, &ci, i);
    for (int k = 0; k < count; k++) out[(size_t)i * count + k] = bus_peek(nes, addrs[k]);
}

__global__ void k_hash(State* st, u8* pram, u8* cram, const u8* prg, const u8* chr, CartInfo ci, u64* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    Nes nes = dev_view(st, pram, cram, prg, chr, &ci, i);
    out[i] = state_hash(nes);
}

__global__ void k_ram(const State* st, u8* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    for (int k = 0; k < 0x800; k++) out[(size_t)i * 0x800 + k] = st[i].ram[k];
}

__global__ void k_polled(const State* st, u8* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    out[i] = st[i].pads.polled;
}

// dst[i] = src[idx[i]] (idx null: every element copies src[fixed]).
__global__ void k_gather(State* dst, const State* src, u8* dp, const u8* sp, u8* dc, const u8* sc, const i32* idx, int fixed, u32 pr, u32 cr, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int s = idx ? idx[i] : fixed;
    const u64* a = (const u64*)&src[s];
    u64* b = (u64*)&dst[i];
    for (size_t k = 0; k < sizeof(State) / 8; k++) b[k] = a[k];
    const u64* pa = (const u64*)(sp + (size_t)s * pr);
    u64* pb = (u64*)(dp + (size_t)i * pr);
    for (u32 k = 0; k < pr / 8; k++) pb[k] = pa[k];
    const u64* ca = (const u64*)(sc + (size_t)s * cr);
    u64* cb = (u64*)(dc + (size_t)i * cr);
    for (u32 k = 0; k < cr / 8; k++) cb[k] = ca[k];
}

bool gpu_available() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess) return false;
    return count > 0;
}

static bool rom_to_device(Rom* rom) {
    if (rom->d_prg) return true;
    CHECK(cudaMalloc(&rom->d_prg, rom->prg.size()));
    CHECK(cudaMemcpy(rom->d_prg, rom->prg.data(), rom->prg.size(), cudaMemcpyHostToDevice));
    size_t cs = rom->chr.empty() ? 8 : rom->chr.size();
    CHECK(cudaMalloc(&rom->d_chr, cs));
    if (!rom->chr.empty()) CHECK(cudaMemcpy(rom->d_chr, rom->chr.data(), rom->chr.size(), cudaMemcpyHostToDevice));
    return true;
}

void gpu_rom_free(Rom* rom) {
    if (rom->d_prg) cudaFree(rom->d_prg);
    if (rom->d_chr) cudaFree(rom->d_chr);
    rom->d_prg = rom->d_chr = nullptr;
}

static bool gpu_alloc(Gpu* g) {
    static_assert(sizeof(State) % 8 == 0, "State must be a multiple of 8 bytes");
    if (!rom_to_device(g->rom)) return false;
    CHECK(cudaMalloc(&g->st, (size_t)g->n * sizeof(State)));
    CHECK(cudaMalloc(&g->pram, (size_t)g->n * g->pr + 8));
    CHECK(cudaMalloc(&g->cram, (size_t)g->n * g->cr + 8));
    return true;
}

void* gpu_new(Rom* rom, int n) {
    Gpu* g = new Gpu;
    g->rom = rom;
    g->n = n;
    g->pr = rom->ci.prg_ram_size;
    g->cr = rom->ci.chr_ram_size;
    if (!gpu_alloc(g)) {
        gpu_free(g);
        return nullptr;
    }
    return g;
}

void gpu_free(void* p) {
    Gpu* g = (Gpu*)p;
    if (!g) return;
    cudaFree(g->st);
    cudaFree(g->pram);
    cudaFree(g->cram);
    cudaFree(g->st2);
    cudaFree(g->pram2);
    cudaFree(g->cram2);
    cudaFree(g->io);
    delete g;
}

static bool io_reserve(Gpu* g, size_t bytes) {
    if (bytes <= g->io_cap) return true;
    cudaFree(g->io);
    g->io = nullptr;
    g->io_cap = 0;
    CHECK(cudaMalloc(&g->io, bytes));
    g->io_cap = bytes;
    return true;
}

static bool finish(const char* what) {
    if (!ok(cudaGetLastError(), what)) return false;
    return ok(cudaDeviceSynchronize(), what);
}

bool gpu_upload(void* p, int first, int count, const State* st, const u8* pram, const u8* cram) {
    Gpu* g = (Gpu*)p;
    CHECK(cudaMemcpy(g->st + first, st, (size_t)count * sizeof(State), cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(g->pram + (size_t)first * g->pr, pram, (size_t)count * g->pr, cudaMemcpyHostToDevice));
    if (g->cr) CHECK(cudaMemcpy(g->cram + (size_t)first * g->cr, cram, (size_t)count * g->cr, cudaMemcpyHostToDevice));
    return true;
}

bool gpu_download(void* p, int first, int count, State* st, u8* pram, u8* cram) {
    Gpu* g = (Gpu*)p;
    CHECK(cudaMemcpy(st, g->st + first, (size_t)count * sizeof(State), cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(pram, g->pram + (size_t)first * g->pr, (size_t)count * g->pr, cudaMemcpyDeviceToHost));
    if (g->cr) CHECK(cudaMemcpy(cram, g->cram + (size_t)first * g->cr, (size_t)count * g->cr, cudaMemcpyDeviceToHost));
    return true;
}

bool gpu_step(void* p, const u32* pads, int frames) {
    Gpu* g = (Gpu*)p;
    size_t bytes = (size_t)g->n * frames * sizeof(u32);
    if (!io_reserve(g, bytes)) return false;
    CHECK(cudaMemcpy(g->io, pads, bytes, cudaMemcpyHostToDevice));
    k_step<<<blocks(g->n), BLOCK>>>(g->st, g->pram, g->cram, (const u8*)g->rom->d_prg, (const u8*)g->rom->d_chr, g->rom->ci,
                                   (const u32*)g->io, frames, g->n);
    return finish("step kernel");
}

bool gpu_peek(void* p, const u16* addrs, int count, u8* out) {
    Gpu* g = (Gpu*)p;
    size_t a = ((size_t)count * 2 + 7) & ~(size_t)7, o = (size_t)g->n * count;
    if (!io_reserve(g, a + o)) return false;
    CHECK(cudaMemcpy(g->io, addrs, (size_t)count * 2, cudaMemcpyHostToDevice));
    u8* d_out = (u8*)g->io + a;
    k_peek<<<blocks(g->n), BLOCK>>>(g->st, g->pram, g->cram, (const u8*)g->rom->d_prg, (const u8*)g->rom->d_chr, g->rom->ci,
                                   (const u16*)g->io, count, d_out, g->n);
    if (!finish("peek kernel")) return false;
    CHECK(cudaMemcpy(out, d_out, o, cudaMemcpyDeviceToHost));
    return true;
}

bool gpu_ram(void* p, u8* out) {
    Gpu* g = (Gpu*)p;
    size_t o = (size_t)g->n * 0x800;
    if (!io_reserve(g, o)) return false;
    k_ram<<<blocks(g->n), BLOCK>>>(g->st, (u8*)g->io, g->n);
    if (!finish("ram kernel")) return false;
    CHECK(cudaMemcpy(out, g->io, o, cudaMemcpyDeviceToHost));
    return true;
}

bool gpu_hash(void* p, u64* out) {
    Gpu* g = (Gpu*)p;
    size_t o = (size_t)g->n * 8;
    if (!io_reserve(g, o)) return false;
    k_hash<<<blocks(g->n), BLOCK>>>(g->st, g->pram, g->cram, (const u8*)g->rom->d_prg, (const u8*)g->rom->d_chr, g->rom->ci,
                                   (u64*)g->io, g->n);
    if (!finish("hash kernel")) return false;
    CHECK(cudaMemcpy(out, g->io, o, cudaMemcpyDeviceToHost));
    return true;
}

bool gpu_polled(void* p, u8* out) {
    Gpu* g = (Gpu*)p;
    if (!io_reserve(g, g->n)) return false;
    k_polled<<<blocks(g->n), BLOCK>>>(g->st, (u8*)g->io, g->n);
    if (!finish("polled kernel")) return false;
    CHECK(cudaMemcpy(out, g->io, g->n, cudaMemcpyDeviceToHost));
    return true;
}

static bool scratch(Gpu* g) {
    if (g->st2) return true;
    CHECK(cudaMalloc(&g->st2, (size_t)g->n * sizeof(State)));
    CHECK(cudaMalloc(&g->pram2, (size_t)g->n * g->pr + 8));
    CHECK(cudaMalloc(&g->cram2, (size_t)g->n * g->cr + 8));
    return true;
}

static bool gather(Gpu* g, const i32* d_idx, int fixed) {
    if (!scratch(g)) return false;
    k_gather<<<blocks(g->n), BLOCK>>>(g->st2, g->st, g->pram2, g->pram, g->cram2, g->cram, d_idx, fixed, (u32)g->pr, (u32)g->cr, g->n);
    if (!finish("gather kernel")) return false;
    State* t = g->st; g->st = g->st2; g->st2 = t;
    u8* u = g->pram; g->pram = g->pram2; g->pram2 = u;
    u = g->cram; g->cram = g->cram2; g->cram2 = u;
    return true;
}

bool gpu_gather(void* p, const i32* src) {
    Gpu* g = (Gpu*)p;
    if (!io_reserve(g, (size_t)g->n * 4)) return false;
    CHECK(cudaMemcpy(g->io, src, (size_t)g->n * 4, cudaMemcpyHostToDevice));
    return gather(g, (const i32*)g->io, 0);
}

bool gpu_broadcast(void* p, int index) { return gather((Gpu*)p, nullptr, index); }

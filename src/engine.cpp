// API layer and the CPU backend (one OpenMP loop over the consoles).
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>
#include "backend.h"
#include "emu.h"
#include "multitap.h"

struct mt_rom {
    Rom rom;
};

struct mt_batch {
    Rom* rom;
    int n;
    int backend;
    size_t pr, cr;  // per-console PRG RAM / CHR RAM bytes
    std::vector<State> st;
    std::vector<u8> pram, cram;
    void* gpu;
};

static thread_local std::string g_err;
static int fail(const std::string& e) {
    g_err = e;
    return -1;
}
const char* mt_error(void) { return g_err.c_str(); }

#ifndef MT_CUDA
bool gpu_available() { return false; }
const char* gpu_last_error() { return "built without CUDA"; }
void* gpu_new(Rom*, int) { return nullptr; }
void gpu_free(void*) {}
void gpu_rom_free(Rom*) {}
bool gpu_upload(void*, int, int, const State*, const u8*, const u8*) { return false; }
bool gpu_download(void*, int, int, State*, u8*, u8*) { return false; }
bool gpu_step(void*, const u32*, int) { return false; }
bool gpu_peek(void*, const u16*, int, u8*) { return false; }
bool gpu_ram(void*, u8*) { return false; }
bool gpu_hash(void*, u64*) { return false; }
bool gpu_polled(void*, u8*) { return false; }
bool gpu_gather(void*, const i32*) { return false; }
bool gpu_broadcast(void*, int) { return false; }
#endif

int mt_gpu_available(void) { return gpu_available() ? 1 : 0; }

mt_rom* mt_rom_from_bytes(const uint8_t* data, size_t len, const char* name) {
    mt_rom* r = new mt_rom;
    std::string e = rom_parse(r->rom, data, len, name ? name : "rom");
    if (!e.empty()) {
        delete r;
        g_err = e;
        return nullptr;
    }
    return r;
}

mt_rom* mt_rom_load(const char* path) {
    mt_rom* r = new mt_rom;
    std::string e = rom_load(r->rom, path);
    if (!e.empty()) {
        delete r;
        g_err = e;
        return nullptr;
    }
    return r;
}

void mt_rom_free(mt_rom* rom) {
    if (!rom) return;
    gpu_rom_free(&rom->rom);
    delete rom;
}
int mt_rom_mapper(const mt_rom* rom) { return rom->rom.ci.mapper; }
uint32_t mt_rom_crc(const mt_rom* rom) { return rom->rom.ci.crc; }

static Nes view(mt_batch* b, int i) {
    Nes n;
    n.s = &b->st[i];
    n.prg = b->rom->prg.data();
    n.chr = b->rom->chr.data();
    n.prg_ram = b->pram.data() + (size_t)i * b->pr;
    n.chr_ram = b->cram.data() + (size_t)i * b->cr;
    n.fb = nullptr;
    n.c = &b->rom->ci;
    return n;
}

// Power-on state of one console, in host memory.
static void power_one(Rom* rom, State& st, u8* pram, u8* cram) {
    memset(&st, 0, sizeof st);
    memset(pram, 0, rom->ci.prg_ram_size);
    if (rom->ci.chr_ram_size) memset(cram, 0, rom->ci.chr_ram_size);
    Nes n;
    n.s = &st;
    n.prg = rom->prg.data();
    n.chr = rom->chr.data();
    n.prg_ram = pram;
    n.chr_ram = cram;
    n.fb = nullptr;
    n.c = &rom->ci;
    nes_power(n);
}

void mt_power(mt_batch* b) {
    if (b->backend == MT_GPU) {
        State st;
        std::vector<u8> pram(b->pr), cram(b->cr ? b->cr : 1);
        power_one(b->rom, st, pram.data(), cram.data());
        gpu_upload(b->gpu, 0, 1, &st, pram.data(), cram.data());
        gpu_broadcast(b->gpu, 0);
        return;
    }
    power_one(b->rom, b->st[0], b->pram.data(), b->cram.data());
    mt_broadcast(b, 0);
}

mt_batch* mt_batch_new(mt_rom* rom, int n, int backend) {
    if (n <= 0) {
        g_err = "batch size must be positive";
        return nullptr;
    }
    mt_batch* b = new mt_batch;
    b->rom = &rom->rom;
    b->n = n;
    b->backend = backend;
    b->pr = rom->rom.ci.prg_ram_size;
    b->cr = rom->rom.ci.chr_ram_size;
    b->gpu = nullptr;
    if (backend == MT_GPU) {
        b->gpu = gpu_new(b->rom, n);
        if (!b->gpu) {
            g_err = std::string("GPU backend: ") + gpu_last_error();
            delete b;
            return nullptr;
        }
    } else {
        b->st.resize(n);
        b->pram.resize((size_t)n * b->pr);
        b->cram.resize((size_t)n * b->cr + 1);
    }
    mt_power(b);
    return b;
}

void mt_batch_free(mt_batch* b) {
    if (!b) return;
    if (b->gpu) gpu_free(b->gpu);
    delete b;
}

int mt_batch_size(const mt_batch* b) { return b->n; }
size_t mt_state_size(const mt_batch* b) { return sizeof(State) + b->pr + b->cr; }

#define GPU_CALL(expr) return (expr) ? 0 : fail(gpu_last_error())

int mt_step(mt_batch* b, const uint32_t* pads, int frames) {
    if (b->backend == MT_GPU) GPU_CALL(gpu_step(b->gpu, pads, frames));
#pragma omp parallel for schedule(dynamic, 1) if (b->n > 1)
    for (int i = 0; i < b->n; i++) {
        Nes n = view(b, i);
        for (int f = 0; f < frames; f++) nes_frame(n, pads[(size_t)i * frames + f]);
    }
    return 0;
}

int mt_peek(mt_batch* b, const uint16_t* addrs, int count, uint8_t* out) {
    if (b->backend == MT_GPU) GPU_CALL(gpu_peek(b->gpu, addrs, count, out));
#pragma omp parallel for if (b->n > 64)
    for (int i = 0; i < b->n; i++) {
        Nes n = view(b, i);
        for (int k = 0; k < count; k++) out[(size_t)i * count + k] = bus_peek(n, addrs[k]);
    }
    return 0;
}

int mt_ram(mt_batch* b, uint8_t* out) {
    if (b->backend == MT_GPU) GPU_CALL(gpu_ram(b->gpu, out));
    for (int i = 0; i < b->n; i++) memcpy(out + (size_t)i * 0x800, b->st[i].ram, 0x800);
    return 0;
}

int mt_hash(mt_batch* b, uint64_t* out) {
    if (b->backend == MT_GPU) GPU_CALL(gpu_hash(b->gpu, (u64*)out));
#pragma omp parallel for if (b->n > 64)
    for (int i = 0; i < b->n; i++) {
        Nes n = view(b, i);
        out[i] = state_hash(n);
    }
    return 0;
}

int mt_polled(mt_batch* b, uint8_t* out) {
    if (b->backend == MT_GPU) GPU_CALL(gpu_polled(b->gpu, out));
    for (int i = 0; i < b->n; i++) out[i] = b->st[i].pads.polled;
    return 0;
}

int mt_gather(mt_batch* b, const int32_t* src) {
    for (int i = 0; i < b->n; i++)
        if (src[i] < 0 || src[i] >= b->n) return fail("gather index out of range");
    if (b->backend == MT_GPU) GPU_CALL(gpu_gather(b->gpu, src));
    std::vector<State> st(b->n);
    std::vector<u8> pram(b->pram.size()), cram(b->cram.size());
#pragma omp parallel for if (b->n > 64)
    for (int i = 0; i < b->n; i++) {
        st[i] = b->st[src[i]];
        memcpy(&pram[(size_t)i * b->pr], &b->pram[(size_t)src[i] * b->pr], b->pr);
        if (b->cr) memcpy(&cram[(size_t)i * b->cr], &b->cram[(size_t)src[i] * b->cr], b->cr);
    }
    b->st.swap(st);
    b->pram.swap(pram);
    b->cram.swap(cram);
    return 0;
}

int mt_broadcast(mt_batch* b, int index) {
    if (index < 0 || index >= b->n) return fail("index out of range");
    if (b->backend == MT_GPU) GPU_CALL(gpu_broadcast(b->gpu, index));
    for (int i = 0; i < b->n; i++) {
        if (i == index) continue;
        b->st[i] = b->st[index];
        memcpy(&b->pram[(size_t)i * b->pr], &b->pram[(size_t)index * b->pr], b->pr);
        if (b->cr) memcpy(&b->cram[(size_t)i * b->cr], &b->cram[(size_t)index * b->cr], b->cr);
    }
    return 0;
}

static bool fetch(mt_batch* b, int first, int count, State* st, u8* pram, u8* cram) {
    if (b->backend == MT_GPU) return gpu_download(b->gpu, first, count, st, pram, cram);
    memcpy(st, &b->st[first], (size_t)count * sizeof(State));
    memcpy(pram, &b->pram[(size_t)first * b->pr], (size_t)count * b->pr);
    if (b->cr) memcpy(cram, &b->cram[(size_t)first * b->cr], (size_t)count * b->cr);
    return true;
}

static bool store(mt_batch* b, int first, int count, const State* st, const u8* pram, const u8* cram) {
    if (b->backend == MT_GPU) return gpu_upload(b->gpu, first, count, st, pram, cram);
    memcpy(&b->st[first], st, (size_t)count * sizeof(State));
    memcpy(&b->pram[(size_t)first * b->pr], pram, (size_t)count * b->pr);
    if (b->cr) memcpy(&b->cram[(size_t)first * b->cr], cram, (size_t)count * b->cr);
    return true;
}

// Saved layout: all States, then all PRG RAMs, then all CHR RAMs.
static int save_range(mt_batch* b, int first, int count, uint8_t* out) {
    std::vector<State> st(count);
    u8* pram = out + (size_t)count * sizeof(State);
    u8* cram = pram + (size_t)count * b->pr;
    if (!fetch(b, first, count, st.data(), pram, cram)) return fail(gpu_last_error());
    memcpy(out, st.data(), (size_t)count * sizeof(State));
    return 0;
}

static int load_range(mt_batch* b, int first, int count, const uint8_t* in) {
    std::vector<State> st(count);
    memcpy(st.data(), in, (size_t)count * sizeof(State));
    const u8* pram = in + (size_t)count * sizeof(State);
    const u8* cram = pram + (size_t)count * b->pr;
    return store(b, first, count, st.data(), pram, cram) ? 0 : fail(gpu_last_error());
}

int mt_save(mt_batch* b, int index, uint8_t* out) {
    if (index < 0 || index >= b->n) return fail("index out of range");
    return save_range(b, index, 1, out);
}
int mt_load(mt_batch* b, int index, const uint8_t* in) {
    if (index < 0 || index >= b->n) return fail("index out of range");
    return load_range(b, index, 1, in);
}
int mt_save_all(mt_batch* b, uint8_t* out) { return save_range(b, 0, b->n, out); }
int mt_load_all(mt_batch* b, const uint8_t* in) { return load_range(b, 0, b->n, in); }

static const u8 PALETTE[64][3] = {
    {84, 84, 84},    {0, 30, 116},    {8, 16, 144},    {48, 0, 136},    {68, 0, 100},    {92, 0, 48},     {84, 4, 0},      {60, 24, 0},
    {32, 42, 0},     {8, 58, 0},      {0, 64, 0},      {0, 60, 0},      {0, 50, 60},     {0, 0, 0},       {0, 0, 0},       {0, 0, 0},
    {152, 150, 152}, {8, 76, 196},    {48, 50, 236},   {92, 30, 228},   {136, 20, 176},  {160, 20, 100},  {152, 34, 32},   {120, 60, 0},
    {84, 90, 0},     {40, 114, 0},    {8, 124, 0},     {0, 118, 40},    {0, 102, 120},   {0, 0, 0},       {0, 0, 0},       {0, 0, 0},
    {236, 238, 236}, {76, 154, 236},  {120, 124, 236}, {176, 98, 236},  {228, 84, 236},  {236, 88, 180},  {236, 106, 100}, {212, 136, 32},
    {160, 170, 0},   {116, 196, 0},   {76, 208, 32},   {56, 204, 108},  {56, 180, 204},  {60, 60, 60},    {0, 0, 0},       {0, 0, 0},
    {236, 238, 236}, {168, 204, 236}, {188, 188, 236}, {212, 178, 236}, {236, 174, 236}, {236, 174, 212}, {236, 180, 176}, {228, 196, 144},
    {204, 210, 120}, {180, 222, 120}, {168, 226, 144}, {152, 226, 180}, {160, 214, 228}, {160, 162, 160}, {0, 0, 0},       {0, 0, 0}};

int mt_render(mt_batch* b, int index, uint32_t pad, uint8_t* rgb, int advance) {
    if (index < 0 || index >= b->n) return fail("index out of range");
    State st;
    std::vector<u8> pram(b->pr), cram(b->cr + 1);
    if (!fetch(b, index, 1, &st, pram.data(), cram.data())) return fail(gpu_last_error());
    std::vector<u16> fb(256 * 240, 0);
    Nes n;
    n.s = &st;
    n.prg = b->rom->prg.data();
    n.chr = b->rom->chr.data();
    n.prg_ram = pram.data();
    n.chr_ram = cram.data();
    n.fb = fb.data();
    n.c = &b->rom->ci;
    nes_frame(n, pad);
    for (int i = 0; i < 256 * 240; i++) {
        u16 px = fb[i];
        const u8* c = PALETTE[px & 0x3F];
        int r = c[0], g = c[1], bl = c[2];
        // Colour emphasis dims the other two channels.
        if (px & 0x1C0) {
            if (!(px & 0x040)) r = r * 3 / 4;
            if (!(px & 0x080)) g = g * 3 / 4;
            if (!(px & 0x100)) bl = bl * 3 / 4;
        }
        rgb[i * 3] = (u8)r;
        rgb[i * 3 + 1] = (u8)g;
        rgb[i * 3 + 2] = (u8)bl;
    }
    if (advance && !store(b, index, 1, &st, pram.data(), cram.data())) return fail(gpu_last_error());
    return 0;
}

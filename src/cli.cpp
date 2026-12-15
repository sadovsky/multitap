// mt: command-line front end for testing and benchmarking.
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include "multitap.h"
#include "mt.h"

static double now() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

static void write_ppm(const char* path, const uint8_t* rgb) {
    FILE* f = fopen(path, "wb");
    if (!f) return;
    fprintf(f, "P6\n256 240\n255\n");
    fwrite(rgb, 1, 256 * 240 * 3, f);
    fclose(f);
}

// Run a blargg-style test ROM: status at $6000, signature DE B0 61, text at $6004.
static int cmd_test(mt_rom* rom, int max_frames) {
    mt_batch* b = mt_batch_new(rom, 1, MT_CPU);
    std::vector<uint16_t> addrs;
    for (int i = 0; i < 0x200; i++) addrs.push_back(0x6000 + i);
    std::vector<uint8_t> m(addrs.size());
    uint32_t pad = 0;
    bool seen = false;
    int reset_at = -1;
    for (int f = 0; f < max_frames; f++) {
        uint32_t p = pad;
        if (f == reset_at) p |= 0x10000;
        mt_step(b, &p, 1);
        mt_peek(b, addrs.data(), (int)addrs.size(), m.data());
        bool sig = m[1] == 0xDE && m[2] == 0xB0 && m[3] == 0x61;
        if (!sig) continue;
        if (m[0] == 0x80) {
            seen = true;
            continue;
        }
        if (m[0] == 0x81) {
            if (reset_at < f) reset_at = f + 10;
            continue;
        }
        if (!seen && m[0] == 0) continue;
        printf("result %02X after %d frames\n%s\n", m[0], f + 1, (const char*)&m[4]);
        return m[0] == 0 ? 0 : 1;
    }
    printf("no result after %d frames (status %02X sig %02X%02X%02X)\n%s\n", max_frames, m[0], m[1], m[2], m[3],
           (m[1] == 0xDE) ? (const char*)&m[4] : "");
    return 2;
}

static int usage() {
    fprintf(stderr,
            "usage:\n"
            "  mt info ROM\n"
            "  mt test ROM [max_frames]            run a blargg test ROM ($6000 protocol)\n"
            "  mt run ROM FRAMES [--shot out.ppm] [--hash N]   run one console, print RAM hashes every N frames\n"
            "  mt bench ROM [--n N] [--frames F] [--gpu|--cpu]\n");
    return 64;
}

int main(int argc, char** argv) {
    if (argc < 3) return usage();
    std::string cmd = argv[1];
    mt_rom* rom = mt_rom_load(argv[2]);
    if (!rom) {
        fprintf(stderr, "%s\n", mt_error());
        return 1;
    }
    if (cmd == "info") {
        printf("mapper %d crc %08x\n", mt_rom_mapper(rom), mt_rom_crc(rom));
        return 0;
    }
    if (cmd == "test") return cmd_test(rom, argc > 3 ? atoi(argv[3]) : 3000);
    if (cmd == "text") {
        // Run, then print nametable 0 as text (old test ROMs report on screen only).
        int frames = argc > 3 ? atoi(argv[3]) : 600;
        mt_batch* b = mt_batch_new(rom, 1, MT_CPU);
        uint32_t pad = 0;
        for (int f = 0; f < frames; f++) mt_step(b, &pad, 1);
        std::vector<uint8_t> blob(mt_state_size(b));
        mt_save(b, 0, blob.data());
        const State* st = (const State*)blob.data();
        for (int y = 0; y < 30; y++) {
            std::string line;
            for (int x = 0; x < 32; x++) {
                uint8_t ch = st->ppu.nt_ram[(st->ppu.nt_map[0] & 0xFFF) + y * 32 + x];
                line += (ch >= 32 && ch < 127) ? (char)ch : ' ';
            }
            size_t e = line.find_last_not_of(' ');
            if (e != std::string::npos) printf("%s\n", line.substr(0, e + 1).c_str());
        }
        return 0;
    }
    if (cmd == "run") {
        if (argc < 4) return usage();
        int frames = atoi(argv[3]), every = 0, t0 = -1, t1 = -1;
        const char* shot = nullptr;
        std::vector<uint32_t> pads;
        for (int i = 4; i < argc; i++) {
            if (!strcmp(argv[i], "--shot") && i + 1 < argc) shot = argv[++i];
            else if (!strcmp(argv[i], "--hash") && i + 1 < argc) every = atoi(argv[++i]);
            else if (!strcmp(argv[i], "--pads") && i + 1 < argc) {
                // Raw little-endian u32 per frame.
                FILE* f = fopen(argv[++i], "rb");
                if (!f) { fprintf(stderr, "cannot open pads\n"); return 1; }
                uint32_t p;
                while (fread(&p, 4, 1, f) == 1) pads.push_back(p);
                fclose(f);
            } else if (!strcmp(argv[i], "--trace") && i + 2 < argc) {
                t0 = atoi(argv[++i]);
                t1 = atoi(argv[++i]);
            }
        }
        mt_batch* b = mt_batch_new(rom, 1, MT_CPU);
        uint64_t h;
        std::vector<uint8_t> blob(mt_state_size(b));
        uint64_t last_cyc = 0;
        for (int f = 0; f < frames; f++) {
            uint32_t pad = f < (int)pads.size() ? pads[f] : 0;
            mt_step(b, &pad, 1);
            if (every && (f + 1) % every == 0) {
                mt_hash(b, &h);
                printf("%d %016llx\n", f + 1, (unsigned long long)h);
            }
            if (f >= t0 - 1 && f <= t1) {
                mt_save(b, 0, blob.data());
                const State* st = (const State*)blob.data();
                if (f >= t0)
                    printf("frame %d pad %02x cycles %llu pc %04x dmc_bytes %u dmc_period %u irq %x fc_mode %d ctrl %02x mask %02x polled %d ppu %u.%lld f%u\n", f, pad,
                           (unsigned long long)(st->cpu.cyc - last_cyc), st->cpu.pc, st->apu.dmc_bytes, st->apu.dmc_period,
                           st->cpu.irq_line, st->apu.fc_mode, st->ppu.ctrl, st->ppu.mask, st->pads.polled,
                           st->ppu.scanline, (long long)(3 * st->cpu.cyc + 2 - st->ppu.line_start), st->ppu.frame);
                last_cyc = st->cpu.cyc;
            }
        }
        if (shot) {
            std::vector<uint8_t> rgb(256 * 240 * 3);
            mt_render(b, 0, 0, rgb.data(), 0);
            write_ppm(shot, rgb.data());
        }
        mt_hash(b, &h);
        printf("final %016llx\n", (unsigned long long)h);
        return 0;
    }
    if (cmd == "bench") {
        int n = 1024, frames = 600, backend = mt_gpu_available() ? MT_GPU : MT_CPU, chunk = 60;
        for (int i = 3; i < argc; i++) {
            if (!strcmp(argv[i], "--n") && i + 1 < argc) n = atoi(argv[++i]);
            else if (!strcmp(argv[i], "--frames") && i + 1 < argc) frames = atoi(argv[++i]);
            else if (!strcmp(argv[i], "--chunk") && i + 1 < argc) chunk = atoi(argv[++i]);
            else if (!strcmp(argv[i], "--gpu")) backend = MT_GPU;
            else if (!strcmp(argv[i], "--cpu")) backend = MT_CPU;
        }
        mt_batch* b = mt_batch_new(rom, n, backend);
        if (!b) {
            fprintf(stderr, "%s\n", mt_error());
            return 1;
        }
        // Different input per console so the states diverge like a real search.
        std::vector<uint32_t> pads((size_t)n * chunk);
        uint32_t seed = 12345;
        double t0 = now();
        int done = 0;
        while (done < frames) {
            for (auto& p : pads) {
                seed = seed * 1664525u + 1013904223u;
                p = (seed >> 24) & 0xFF;
            }
            if (mt_step(b, pads.data(), chunk) != 0) {
                fprintf(stderr, "%s\n", mt_error());
                return 1;
            }
            done += chunk;
        }
        std::vector<uint64_t> h(n);
        mt_hash(b, h.data());
        double dt = now() - t0;
        uint64_t x = 0;
        for (auto v : h) x ^= v;
        printf("%s n=%d frames=%d: %.2fs, %.0f frames/s total, %.1f fps per console, xor %016llx\n",
               backend == MT_GPU ? "gpu" : "cpu", n, done, dt, (double)n * done / dt, done / dt, (unsigned long long)x);
        return 0;
    }
    return usage();
}

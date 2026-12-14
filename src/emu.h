// The whole core in dependency order, plus a few whole-state helpers.
#pragma once
#include "mt.h"
#include "ppu.h"
#include "apu.h"
#include "mapper.h"
#include "core.h"

// Hash of what a game can observe about itself: registers, RAM, cartridge RAM.
// Two states with the same hash at a frame boundary are almost surely the
// same game position (PPU/APU phase is not included).
MT u64 mix64(u64 h, u64 v) {
    h ^= v;
    h *= 0x9E3779B97F4A7C15ull;
    return h ^ (h >> 29);
}

MT_COLD u64 state_hash(Nes& n) {
    State& s = *n.s;
    Cpu& c = s.cpu;
    u64 h = mix64(0x6d756c7469746170ull, c.pc | (u64)c.a << 16 | (u64)c.x << 24 | (u64)c.y << 32 | (u64)c.sp << 40 | (u64)c.p << 48);
    for (u32 i = 0; i < 0x800; i += 8) {
        u64 w = 0;
        for (u32 k = 0; k < 8; k++) w |= (u64)s.ram[i + k] << (8 * k);
        h = mix64(h, w);
    }
    u32 pr = n.c->prg_ram_size;
    for (u32 i = 0; i < pr; i += 8) {
        u64 w = 0;
        for (u32 k = 0; k < 8; k++) w |= (u64)n.prg_ram[i + k] << (8 * k);
        if (w) h = mix64(h, w ^ ((u64)i << 40));
    }
    return h;
}

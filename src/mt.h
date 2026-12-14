// multitap: shared definitions for the emulation core.
//
// The core is written once and compiled twice: by nvcc as CUDA device code
// (one GPU thread per console) and by g++ as the CPU reference. Everything
// that changes while a game runs lives in `State`, which is plain data, so a
// batch of consoles is an array of State and a snapshot is a memcpy.
//
// Timing model. The CPU counts cycles (`cyc`); the PPU and APU are not
// stepped per cycle. They catch up when the CPU touches one of their
// registers and at scheduled events (vblank, IRQ sources, DMC fetches).
// During CPU cycle n a bus access sees the PPU after 3n+1 dots; interrupt
// lines are sampled at the end of the cycle with the PPU at 3n+2 dots.
#pragma once
#include <stdint.h>

typedef uint8_t u8;
typedef uint16_t u16;
typedef uint32_t u32;
typedef uint64_t u64;
typedef int32_t i32;

#ifdef __CUDACC__
#define MT __host__ __device__ __forceinline__
#define MT_COLD __host__ __device__ __noinline__
#else
#define MT static inline __attribute__((always_inline))
#define MT_COLD static __attribute__((noinline))
#endif

enum { MIRROR_H = 0, MIRROR_V = 1, MIRROR_S0 = 2, MIRROR_S1 = 3, MIRROR_4 = 4 };

enum { IRQ_MAPPER = 1, IRQ_FRAME = 2, IRQ_DMC = 4 };

enum { PAGE_NONE = 0, PAGE_ROM = 1, PAGE_RAM = 2, PAGE_RAM_RO = 3 };

// Nametable page sources (top bits of nt_map) and the CHR RAM flag of chr_map.
#define NT_RAM 0u
#define NT_CHR_ROM (1u << 28)
#define NT_EXRAM (2u << 28)
#define NT_FILL (3u << 28)
#define NT_KIND (3u << 28)
#define CHR_RAM (1u << 31)
#define OFF_MASK 0x0FFFFFFFu

#define PRE 261
#define NEVER 0xFFFFFFFFFFFFFFFFull

// Immutable facts about the cartridge, shared by every state of a game.
struct CartInfo {
    u32 prg_size, chr_size;          // ROM bytes (multiples of 8K)
    u32 prg_ram_size, chr_ram_size;  // per-state RAM bytes
    u32 crc;
    u16 mapper;
    u8 submapper, mirror, battery, pad[3];
};

struct Cpu {
    u64 cyc;
    u64 next_event;
    u16 pc;
    u8 a, x, y, sp, p;
    u8 irq_line;
    u8 nmi_line, prev_nmi_line, need_nmi, prev_need_nmi;
    u8 run_irq, prev_run_irq;
    u8 need_halt, need_dummy_read, dmc_dma, oam_dma, oam_dma_page;
    u8 open_bus;
    u8 jammed;
    u8 frame_done;
    u8 pad[2];
};

struct Pads {
    u8 buttons[2];
    u8 shift[2];
    u8 strobe;
    u8 polled;  // the game read a controller port since the frame started
    u8 prev[2]; // buttons held during the previous frame
    // New input becomes visible to the game when the PPU clock reaches this
    // (start of scanline 241, where Mesen samples the host's input).
    u64 switch_at;
};

struct Ppu {
    u64 clock;         // dots executed since power-on
    u64 line_start;    // clock at dot 0 of the current scanline
    u64 next_sync;     // when the CPU must next bring the PPU up to date
    u64 pending_v_at;  // delayed $2006 update: apply when clock reaches this
    u64 mask_at;       // delayed $2001 write: apply when clock reaches this
    u64 a12_last;
    u32 a12_down;
    u32 frame;         // frames started (incremented at scanline 240)
    u32 chr_map[8];
    u32 chr_map_b[8];  // second CHR set (MMC5 background set)
    u32 nt_map[4];
    u16 scanline;
    u16 v, t, pending_v;
    u16 ovf_dot;       // dot at which this line's sprite overflow is flagged (0 = none)
    u16 eval_line;
    u8 x, w, ctrl, mask, status, oam_addr, read_buf, latch;
    u8 prevent_vbl;
    u8 eval_count, eval_s0;
    u8 eval_idx[8];    // sprites chosen on this line, for the next one
    u8 s0_on, s0_mask, s0_x;  // sprite 0 on the line being drawn
    u8 want_a12, want_fetch, mmc5;
    u8 chr_last_b;
    u8 pending_mask;
    u8 pad[2];
    u8 oam[256];
    u8 pal[32];
    u8 nt_ram[0x1000];
    u8 bgbuf[280];     // background pixels of the line before fine-X (0 = transparent)
    u8 sprbuf[256];    // sprite pixels: bits 0-4 colour, bit 5 behind-background
};

struct Apu {
    u64 next_event;
    u64 fc_base;       // cycle the frame sequence counts from
    u64 fc_write_at;   // delayed $4017 write lands at this cycle
    u64 fc_block;      // a frame tick on this cycle is suppressed
    u64 len_at;        // pending length reloads/halts apply at this cycle
    u64 dmc_next;      // cycle of the next DMC output clock
    u64 dmc_start_at;  // delayed DMC DMA start after enabling
    u16 dmc_addr, dmc_sample_addr, dmc_bytes, dmc_sample_len, dmc_period;
    u8 fc_mode, fc_step, fc_inhibit, fc_new;
    u8 fc_pending;
    u8 len[4], halt[4], enabled[4];
    u8 len_reload[4], len_prev[4], new_halt[4];
    u8 dmc_irq_en, dmc_loop, dmc_buf_empty, dmc_buf, dmc_shift, dmc_bits, dmc_silence, dmc_level;
    u8 pad[5];
};

struct MapState {
    u64 next_event;    // CPU cycle of the next mapper-timed event
    u64 irq_sync;      // cycle up to which the cycle-driven counter has run
    u64 last_write;    // MMC1: cycle of the previous register write
    u32 irq_counter;
    u32 x32[2];
    u16 irq_latch;
    u8 irq_enabled, irq_reload, irq_mode, irq_delay;
    u8 cmd, shift, shift_n, latch0, latch1, block, init_state, clock4;
    u8 reg[16];
    u8 m5[64];         // MMC5 registers
    u8 exram[1024];
    u8 pad[2];
};

// Everything that changes, except the two variable-size RAMs.
struct State {
    Cpu cpu;
    Ppu ppu;
    Apu apu;
    MapState map;
    Pads pads;
    u32 prg_off[5];    // the five 8K CPU pages at $6000..$FFFF
    u8 prg_kind[5];
    u8 pad[3];
    u8 ram[0x800];
};

// A console during a run: pointers to its state and the shared ROM.
struct Nes {
    State* s;
    const u8* prg;
    const u8* chr;
    u8* prg_ram;
    u8* chr_ram;
    u16* fb;           // 256x240 palette index + emphasis, or null (headless)
    const CartInfo* c;
};

// ---- forward declarations (the pieces call each other)
MT_COLD void ppu_run_to(Nes& n, u64 target);
MT_COLD void ppu_schedule(Nes& n);
MT_COLD u8 ppu_read_reg(Nes& n, u16 reg);
MT_COLD void ppu_write_reg(Nes& n, u16 reg, u8 v);
MT void ppu_a12(Nes& n, u64 clock, bool high);
MT_COLD void apu_run_to(Nes& n, u64 cyc);
MT_COLD u8 apu_read_status(Nes& n);
MT_COLD void apu_write(Nes& n, u16 addr, u8 v);
MT_COLD void apu_reset(Nes& n, bool soft);
MT void dmc_fill(Nes& n, u8 v);
MT u8 bus_peek(Nes& n, u16 addr);
MT_COLD void mapper_init(Nes& n);
MT_COLD void mapper_write(Nes& n, u16 addr, u8 v);
MT bool mapper_read_6000(Nes& n, u16 addr, u8& out);
MT_COLD u8 mapper_read_low(Nes& n, u16 addr);
MT_COLD void mapper_a12_rise(Nes& n);
MT_COLD void mapper_chr_fetched(Nes& n, u16 addr);
MT_COLD void mapper_run_to(Nes& n, u64 cyc);
MT_COLD void mmc5_line(Nes& n, u32 d0, u32 d1);
MT void mmc5_vblank(Nes& n);
MT u64 mmc5_next_sync(Nes& n);
MT_COLD void mmc5_fetch_tile(Nes& n, u16 v, u8& pal, u8& lo, u8& hi);
MT u8 mmc5_nt_read(Nes& n, u32 kind, u16 addr);
MT void mmc5_nt_write(Nes& n, u32 kind, u16 addr, u8 v);

MT u64 min64(u64 a, u64 b) { return a < b ? a : b; }
MT u64 max64(u64 a, u64 b) { return a > b ? a : b; }
MT u32 min32(u32 a, u32 b) { return a < b ? a : b; }
MT u32 max32(u32 a, u32 b) { return a > b ? a : b; }

// Recompute when the CPU must next stop to let the other chips catch up.
MT void resched(Nes& n) {
    State& s = *n.s;
    s.cpu.next_event = min64(min64(s.ppu.next_sync / 3, s.apu.next_event), s.map.next_event);
}

// PPU dots executed as seen by a bus access in the current cycle.
MT u64 ppu_now(Nes& n) { return 3 * n.s->cpu.cyc + 1; }

#ifndef MT_PAD_DOT
#define MT_PAD_DOT 1
#endif
// Buttons as the console sees them right now.
MT u8 pad_now(Nes& n, int i) {
    Pads& p = n.s->pads;
    return ppu_now(n) >= p.switch_at ? p.buttons[i] : p.prev[i];
}

MT void set_irq(Nes& n, u8 src, bool on) {
    if (on) n.s->cpu.irq_line |= src;
    else n.s->cpu.irq_line &= (u8)~src;
}

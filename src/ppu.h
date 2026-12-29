// PPU. Runs lazily: ppu_run_to(n) executes dots until n have been executed
// since power-on, a scanline segment at a time. Without video the visible
// lines cost almost nothing: only the scroll counters, sprite evaluation, the
// sprite-0 test and mapper address-line watching are kept.
#pragma once
#include "mt.h"

MT bool rendering(Nes& n) { return (n.s->ppu.mask & 0x18) != 0; }
MT bool in_vblank_lines(Ppu& p) { return p.scanline >= 240 && p.scanline != PRE; }

MT_COLD void ppu_reset(Nes& n) {
    Ppu& p = n.s->ppu;
    p.line_start = p.clock;
    p.scanline = 0;
    p.pending_v_at = NEVER;
    p.mask_at = NEVER;
    p.a12_last = p.clock;
    p.a12_down = 0;
    p.ctrl = p.mask = p.status = 0;
    p.w = 0;
    p.x = 0;
    p.t = p.v = 0;
    p.read_buf = 0;
    p.prevent_vbl = 0;
    p.oam_addr = 0;
    p.ovf_dot = 0;
    p.s0_on = 0;
    p.eval_count = 0;
    p.eval_line = 0xFFFF;
    p.frame = 0;
    n.s->cpu.nmi_line = 0;
}

MT_COLD void ppu_power(Nes& n) { ppu_reset(n); }

// ------------------------------------------------------------ memory

MT u8 chr_byte(Nes& n, u32 e, u16 addr) {
    u32 o = (e & OFF_MASK) + (addr & 0x3FF);
    return (e & CHR_RAM) ? n.chr_ram[o] : n.chr[o];
}

// Pattern read through the sprite/common CHR set.
MT u8 chr_read(Nes& n, u16 addr) { return chr_byte(n, n.s->ppu.chr_map[(addr >> 10) & 7], addr); }

MT u8 chr_read_bg(Nes& n, u16 addr) {
    Ppu& p = n.s->ppu;
    if (p.mmc5 && (p.ctrl & 0x20)) return chr_byte(n, p.chr_map_b[(addr >> 10) & 7], addr);
    return chr_byte(n, p.chr_map[(addr >> 10) & 7], addr);
}

MT u8 nt_read(Nes& n, u16 addr) {
    Ppu& p = n.s->ppu;
    u32 e = p.nt_map[(addr >> 10) & 3];
    u32 o = (e & OFF_MASK) + (addr & 0x3FF);
    u32 k = e & NT_KIND;
    if (k == NT_RAM) return p.nt_ram[o & 0xFFF];
    if (k == NT_CHR_ROM) return n.chr[o];
    return mmc5_nt_read(n, k, addr);
}

MT void nt_write(Nes& n, u16 addr, u8 v) {
    Ppu& p = n.s->ppu;
    u32 e = p.nt_map[(addr >> 10) & 3];
    u32 o = (e & OFF_MASK) + (addr & 0x3FF);
    u32 k = e & NT_KIND;
    if (k == NT_RAM) p.nt_ram[o & 0xFFF] = v;
    else if (k != NT_CHR_ROM) mmc5_nt_write(n, k, addr, v);
}

MT u8 vram_read(Nes& n, u16 addr) {
    addr &= 0x3FFF;
    if (addr < 0x2000) {
        Ppu& p = n.s->ppu;
        if (p.mmc5 && p.chr_last_b && (p.ctrl & 0x20)) return chr_byte(n, p.chr_map_b[addr >> 10], addr);
        return chr_read(n, addr);
    }
    return nt_read(n, addr);
}

MT void vram_write(Nes& n, u16 addr, u8 v) {
    addr &= 0x3FFF;
    if (addr < 0x2000) {
        u32 e = n.s->ppu.chr_map[addr >> 10];
        if (e & CHR_RAM) n.chr_ram[(e & OFF_MASK) + (addr & 0x3FF)] = v;
    } else {
        nt_write(n, addr, v);
    }
}

MT u32 pal_index(u16 addr) {
    u32 a = addr & 0x1F;
    return (a & 0x13) == 0x10 ? (a & 0x0F) : a;
}

// ------------------------------------------------------------ helpers

MT void inc_x(Ppu& p) {
    if ((p.v & 0x001F) == 31) p.v = (p.v & ~0x001F) ^ 0x0400;
    else p.v++;
}

MT void inc_y(Ppu& p) {
    if ((p.v & 0x7000) != 0x7000) {
        p.v += 0x1000;
    } else {
        p.v &= ~0x7000;
        u16 y = (p.v & 0x03E0) >> 5;
        if (y == 29) {
            y = 0;
            p.v ^= 0x0800;
        } else if (y == 31) {
            y = 0;
        } else {
            y++;
        }
        p.v = (p.v & ~0x03E0) | (y << 5);
    }
}

// Feed the address-line watcher. A rise after A12 stayed low long enough
// clocks the mapper's scanline counter.
MT void ppu_a12(Nes& n, u64 clock, bool high) {
    Ppu& p = n.s->ppu;
    if (p.a12_down > 0) {
        u64 d = p.a12_down + (clock - p.a12_last);
        p.a12_down = d > 0x7FFFFFFF ? 0x7FFFFFFF : (u32)d;
    }
    p.a12_last = clock;
    if (!high) {
        if (p.a12_down == 0) p.a12_down = 1;
    } else {
        bool rise = p.a12_down > 10;
        p.a12_down = 0;
        if (rise) mapper_a12_rise(n);
    }
}

// The address step after a $2007 access.
MT void inc_v_access(Nes& n) {
    Ppu& p = n.s->ppu;
    if (in_vblank_lines(p) || !rendering(n)) {
        p.v = (p.v + ((p.ctrl & 4) ? 32 : 1)) & 0x7FFF;
        if (p.want_a12) ppu_a12(n, p.clock, (p.v & 0x1000) != 0);
    } else {
        inc_x(p);
        inc_y(p);
    }
}

// --------------------------------------------------------- registers

MT_COLD u8 ppu_read_reg(Nes& n, u16 reg) {
    ppu_run_to(n, ppu_now(n));
    Ppu& p = n.s->ppu;
    u8 v;
    switch (reg) {
        case 2:
            v = (p.status & 0xE0) | (p.latch & 0x1F);
            p.status &= 0x7F;
            p.w = 0;
            if (p.scanline == 241 && p.clock - p.line_start == 1) p.prevent_vbl = 1;
            n.s->cpu.nmi_line = 0;
            break;
        case 4: {
            u32 dot = (u32)(p.clock - p.line_start);
            if (p.scanline < 240 && rendering(n)) {
                // During rendering the port shows what sprite evaluation is looking at.
                bool have = p.eval_line == p.scanline;
                if (dot <= 64) {
                    v = 0xFF;
                } else if (dot <= 256) {
                    u32 i = (dot - 65) / 2;
                    v = p.oam[(i > 63 ? 63 : i) * 4];
                } else if (dot <= 320) {
                    u32 slot = (dot - 257) / 8, st = (dot - 257) % 8;
                    if (st > 3) st = 3;
                    v = (have && slot < p.eval_count) ? p.oam[p.eval_idx[slot] * 4 + st] : 0xFF;
                } else {
                    v = (have && p.eval_count > 0) ? p.oam[p.eval_idx[0] * 4] : 0xFF;
                }
            } else {
                v = p.oam[p.oam_addr];
            }
        } break;
        case 7: {
            u16 addr = p.v & 0x3FFF;
            v = p.read_buf;
            p.read_buf = vram_read(n, addr);
            if (addr >= 0x3F00) v = p.pal[pal_index(addr)] | (p.latch & 0xC0);
            inc_v_access(n);
        } break;
        default: v = p.latch; break;
    }
    p.latch = v;
    ppu_schedule(n);
    resched(n);
    return v;
}

MT_COLD void ppu_write_reg(Nes& n, u16 reg, u8 v) {
    ppu_run_to(n, ppu_now(n));
    Ppu& p = n.s->ppu;
    p.latch = v;
    switch (reg) {
        case 0:
            p.t = (p.t & 0xF3FF) | ((v & 3) << 10);
            p.ctrl = v;
            n.s->cpu.nmi_line = (v & 0x80) && (p.status & 0x80);
            break;
        case 1:
            // Takes effect one dot later.
            if (p.mask_at != NEVER) p.mask = p.pending_mask;
            p.pending_mask = v;
            p.mask_at = p.clock + 1;
            break;
        case 3: p.oam_addr = v; break;
        case 4:
            if (in_vblank_lines(p) || !rendering(n)) {
                p.oam[p.oam_addr] = (p.oam_addr & 3) == 2 ? (v & 0xE3) : v;
                p.oam_addr++;
            } else {
                p.oam_addr += 4;
            }
            break;
        case 5:
            if (!p.w) {
                p.t = (p.t & 0xFFE0) | (v >> 3);
                p.x = v & 7;
            } else {
                p.t = (p.t & 0x8C1F) | ((v & 7) << 12) | ((v & 0xF8) << 2);
            }
            p.w ^= 1;
            break;
        case 6:
            if (!p.w) {
                p.t = (p.t & 0x00FF) | ((v & 0x3F) << 8);
            } else {
                p.t = (p.t & 0xFF00) | v;
                p.pending_v = p.t;
                p.pending_v_at = p.clock + 3;
            }
            p.w ^= 1;
            break;
        case 7: {
            u16 addr = p.v & 0x3FFF;
            if (addr >= 0x3F00) {
                p.pal[pal_index(addr)] = v & 0x3F;
            } else {
                bool idle = in_vblank_lines(p) || !rendering(n);
                vram_write(n, addr, idle ? v : (u8)addr);
            }
            inc_v_access(n);
        } break;
        default: break;
    }
    ppu_schedule(n);
    resched(n);
}

// ------------------------------------------------------------ fetches

// Fetch one background tile at the current v into bgbuf[pos..pos+8].
MT_COLD void fetch_tile(Nes& n, u32 pos) {
    Ppu& p = n.s->ppu;
    u16 v = p.v;
    u8 pal, lo, hi;
    if (p.mmc5) {
        mmc5_fetch_tile(n, v, pal, lo, hi);
    } else {
        u8 tile = nt_read(n, 0x2000 | (v & 0x0FFF));
        u8 at = nt_read(n, 0x23C0 | (v & 0x0C00) | ((v >> 4) & 0x38) | ((v >> 2) & 0x07));
        pal = (at >> (((v >> 4) & 4) | (v & 2))) & 3;
        u16 a = ((p.ctrl & 0x10) << 8) | (tile << 4) | ((v >> 12) & 7);
        lo = chr_read_bg(n, a);
        hi = chr_read_bg(n, a + 8);
        if (p.want_fetch) mapper_chr_fetched(n, a + 8);
    }
    u8 col = pal << 2;
    for (u32 b = 0; b < 8; b++) {
        u8 px = ((lo >> (7 - b)) & 1) | (((hi >> (7 - b)) & 1) << 1);
        p.bgbuf[pos + b] = px ? (col | px) : 0;
    }
}

// Sprite evaluation for the next line, the way the hardware walks OAM
// (including the diagonal read bug once eight sprites are found).
MT_COLD void evaluate_sprites(Nes& n) {
    Ppu& p = n.s->ppu;
    int line = p.scanline;
    int h = (p.ctrl & 0x20) ? 16 : 8;
    p.eval_line = p.scanline;
    p.eval_count = 0;
    p.eval_s0 = 0;
    p.ovf_dot = 0;
    u32 i = p.oam_addr >> 2, m = p.oam_addr & 3;
    u32 dot = 65, count = 0;
    // Phase 1: find up to eight sprites.
    for (;;) {
        int y = p.oam[(i * 4 + m) & 0xFF];
        if (line >= y && line < y + h) {
            if (i == 0) p.eval_s0 = 1;
            p.eval_idx[count++] = (u8)i;
            dot += 8;
            m = 0;
            i = (i + 1) & 63;
            if (i == 0 || count == 8) break;
        } else {
            dot += 2;
            i = (i + 1) & 63;
            if (i == 0) break;
        }
    }
    p.eval_count = (u8)count;
    if (i == 0 || count < 8) return;
    // Phase 2: overflow search with the m increment bug.
    while (dot < 256) {
        int y = p.oam[i * 4 + m];
        if (line >= y && line < y + h) {
            p.ovf_dot = (u16)(dot + 1);
            return;
        }
        i = (i + 1) & 63;
        m = (m + 1) & 3;
        dot += 2;
        if (i == 0) return;
    }
}

MT u8 rev8(u8 b) {
    b = (u8)((b & 0xF0) >> 4 | (b & 0x0F) << 4);
    b = (u8)((b & 0xCC) >> 2 | (b & 0x33) << 2);
    b = (u8)((b & 0xAA) >> 1 | (b & 0x55) << 1);
    return b;
}

// Load the sprites chosen on this line: pattern fetches for the next line.
MT_COLD void load_sprites(Nes& n) {
    Ppu& p = n.s->ppu;
    bool video = n.fb != 0;
    bool valid = p.eval_line == p.scanline && p.scanline < 240;
    u32 count = valid ? p.eval_count : 0;
    int line = p.scanline;
    bool tall = (p.ctrl & 0x20) != 0;
    bool need_all = video || p.want_fetch;
    p.s0_on = 0;
    if (video)
        for (u32 i = 0; i < 256; i++) p.sprbuf[i] = 0;
    if (count == 0 || !(need_all || p.eval_s0)) return;
    u32 last = need_all ? count : 1;
    // Fetch in the console's order, first sprite first: the MMC2 switches banks
    // between the fetches.
    u8 got[8][2];
    for (u32 slot = 0; slot < last; slot++) {
        u32 i = p.eval_idx[slot] * 4;
        u8 tile = p.oam[i + 1];
        int row = (line - p.oam[i]) & (tall ? 15 : 7);
        if (p.oam[i + 2] & 0x80) row = (tall ? 15 : 7) - row;
        u16 addr;
        if (tall) addr = (u16)(((tile & 1) << 12) | (((tile & 0xFE) + (row >> 3)) << 4) | (row & 7));
        else addr = (u16)(((p.ctrl & 0x08) << 9) | (tile << 4) | row);
        got[slot][0] = chr_read(n, addr);
        got[slot][1] = chr_read(n, addr + 8);
        if (p.want_fetch) mapper_chr_fetched(n, addr + 8);
    }
    for (int slot = (int)last - 1; slot >= 0; slot--) {
        u32 i = p.eval_idx[slot] * 4;
        u8 attr = p.oam[i + 2], x = p.oam[i + 3], lo = got[slot][0], hi = got[slot][1];
        if (attr & 0x40) {
            lo = rev8(lo);
            hi = rev8(hi);
        }
        if (slot == 0 && p.eval_s0) {
            p.s0_on = 1;
            p.s0_mask = lo | hi;
            p.s0_x = x;
        }
        if (video) {
            u8 base = 0x10 | ((attr & 3) << 2) | (attr & 0x20);
            for (u32 b = 0; b < 8; b++) {
                u8 px = ((lo >> (7 - b)) & 1) | (((hi >> (7 - b)) & 1) << 1);
                u32 xx = x + b;
                if (px && xx < 256) p.sprbuf[xx] = base | px;
            }
        }
    }
}

// Sprite-0 test and (with video) pixel output for dots d0..d1 of a visible line.
MT_COLD void pixels(Nes& n, u32 d0, u32 d1) {
    Ppu& p = n.s->ppu;
    u32 x0 = max32(d0, 1) - 1, x1 = min32(d1, 257) - 1;
    if (x0 >= x1) return;
    bool ren = rendering(n);
    u32 fx = p.x;
    if (ren && p.s0_on && !(p.status & 0x40) && (p.mask & 0x18) == 0x18) {
        u32 sx = p.s0_x;
        u32 lo = max32(x0, sx), hi = min32(min32(x1, sx + 8), 255);
        u32 clip = (p.mask & 0x06) == 0x06 ? 0 : 8;
        for (u32 x = max32(lo, clip); x < hi; x++) {
            if ((p.s0_mask & (0x80 >> (x - sx))) && (p.bgbuf[x + fx] & 3)) {
                p.status |= 0x40;
                break;
            }
        }
    }
    if (n.fb) {
        u16* fb = n.fb + p.scanline * 256;
        u16 emph = (u16)((p.mask & 0xE0) << 1);
        u8 grey = (p.mask & 1) ? 0x30 : 0x3F;
        if (!ren) {
            u32 idx = (p.v & 0x3F00) == 0x3F00 ? pal_index(p.v) : 0;
            u16 c = (p.pal[idx] & grey) | emph;
            for (u32 x = x0; x < x1; x++) fb[x] = c;
            return;
        }
        bool bg_on = p.mask & 0x08, sp_on = p.mask & 0x10;
        u32 bg_clip = (p.mask & 0x02) ? 0 : 8, sp_clip = (p.mask & 0x04) ? 0 : 8;
        for (u32 x = x0; x < x1; x++) {
            u8 bg = (bg_on && x >= bg_clip) ? p.bgbuf[x + fx] : 0;
            u8 sp = (sp_on && x >= sp_clip) ? p.sprbuf[x] : 0;
            u32 idx = 0;
            if ((sp & 3) && (!(bg & 3) || !(sp & 0x20))) idx = sp & 0x1F;
            else if (bg & 3) idx = bg;
            fb[x] = (p.pal[idx] & grey) | emph;
        }
    }
}

// A12 activity of a rendering line between dots d0..d1.
MT_COLD void a12_line(Nes& n, u32 d0, u32 d1) {
    Ppu& p = n.s->ppu;
    u64 ls = p.line_start;
    bool bg = (p.ctrl & 0x10) != 0;
#define AT(dot, lvl) if (d0 <= (dot) && (dot) < d1) ppu_a12(n, ls + (dot), (lvl))
    if (d0 < 257) {
        if (bg) {
            // Pattern fetches go high at 5,7 of every 8 dots; the low gaps are
            // too short to count, so only the first rise can matter.
            AT(5, true);
            u32 e = min32(d1, 257);
            if (e > 13) {
                u32 last = ((e - 1 - 5) / 8) * 8 + 5;
                if (last > 5 && last >= d0) {
                    p.a12_down = 0;
                    p.a12_last = ls + last;
                }
            }
        } else {
            AT(1, false);
        }
    }
    if (d1 > 257 && d0 < 321) {
        if (!(p.ctrl & 0x20)) {
            AT(257, false);
            if (p.ctrl & 0x08) {
                AT(261, true);
                u32 e = min32(d1, 321);
                if (e > 269) {
                    u32 last = ((e - 1 - 261) / 8) * 8 + 261;
                    if (last > 261 && last >= d0) {
                        p.a12_down = 0;
                        p.a12_last = ls + last;
                    }
                }
            }
        } else {
            u32 cnt = (p.eval_line == p.scanline || p.scanline == PRE) ? p.eval_count : 0;
            for (u32 i = 0; i < 8; i++) {
                bool l = i < cnt ? (p.oam[p.eval_idx[i] * 4 + 1] & 1) != 0 : true;
                u32 b = 257 + 8 * i;
                AT(b, false);
                AT(b + 4, l);
            }
        }
    }
    if (d1 > 321) {
        AT(321, false);
        AT(325, bg);
        AT(329, false);
        AT(333, bg);
        AT(337, false);
    }
#undef AT
}

// ----------------------------------------------------------- the loop

// Execute dots d0..d1 of the current scanline.
MT_COLD void run_segment(Nes& n, u32 d0, u32 d1) {
    Ppu& p = n.s->ppu;
    u32 line = p.scanline;
    if (line < 240 || line == PRE) {
        // Sprite-0 hit and overflow clear on dot 0 of the pre-render line, the
        // vblank flag one dot later (as Mesen does): a $2002 poll between the
        // two already sees the sprite flags gone.
        if (line == PRE && d0 == 0 && d1 > 0) p.status &= 0x9F;
        if (line == PRE && d0 <= 1 && 1 < d1) {
            p.status &= 0x1F;
            n.s->cpu.nmi_line = 0;
        }
        if (rendering(n)) {
            bool video = n.fb != 0;
            bool fetch = video || p.want_fetch || (p.s0_on && !(p.status & 0x40));
            // Background tiles: one completes on every dot that is a multiple of 8.
            if (d0 <= 256) {
                u32 k = max32((d0 + 7) / 8, 1);
                for (; k <= 32 && 8 * k < d1; k++) {
                    if (fetch) fetch_tile(n, 8 * k + 8);
                    inc_x(p);
                    if (k == 32) inc_y(p);
                }
            }
            if (line != PRE) {
                if (d0 <= 65 && 65 < d1) evaluate_sprites(n);
                u32 od = p.ovf_dot;
                if (od != 0 && d0 <= od && od < d1) p.status |= 0x20;
                pixels(n, d0, d1);
            }
            if (d0 <= 257 && 257 < d1) {
                p.v = (p.v & ~0x041F) | (p.t & 0x041F);
                p.oam_addr = 0;
            }
            if (d0 <= 320 && 320 < d1) load_sprites(n);
            if (line == PRE && d1 > 280 && d0 <= 304) p.v = (p.v & ~0x7BE0) | (p.t & 0x7BE0);
            if (d1 > 328) {
                fetch = video || p.want_fetch || (p.s0_on && !(p.status & 0x40));
                if (d0 <= 328) {
                    if (fetch) fetch_tile(n, 0);
                    inc_x(p);
                }
                if (d0 <= 336 && 336 < d1) {
                    if (fetch) fetch_tile(n, 8);
                    inc_x(p);
                }
            }
            if (p.want_a12) a12_line(n, d0, d1);
            if (p.mmc5) mmc5_line(n, d0, d1);
        } else if (line != PRE && n.fb) {
            pixels(n, d0, d1);
        }
    } else if (line == 240) {
        if (d0 == 0) {
            p.frame++;
            n.s->cpu.frame_done = 1;
            // The frame ends here, possibly in the middle of an instruction:
            // what was held so far stays visible until the switch point.
            n.s->pads.prev[0] = n.s->pads.buttons[0];
            n.s->pads.prev[1] = n.s->pads.buttons[1];
            n.s->pads.switch_at = p.line_start + 341 + MT_PAD_DOT;
            if (p.want_a12) ppu_a12(n, p.line_start, (p.v & 0x1000) != 0);
            if (p.mmc5) mmc5_vblank(n);
        }
    } else if (line == 241 && d0 <= 1 && 1 < d1) {
        if (!p.prevent_vbl) {
            p.status |= 0x80;
            if (p.ctrl & 0x80) n.s->cpu.nmi_line = 1;
        }
        p.prevent_vbl = 0;
    }
}

// Run until `target` dots have been executed.
MT_COLD void ppu_run_to(Nes& n, u64 target) {
#ifdef MT_STATS
    g_ppu++;
#endif
    Ppu& p = n.s->ppu;
    while (p.clock < target) {
        if (p.clock >= p.mask_at) {
            p.mask_at = NEVER;
            bool was = (p.mask & 0x18) != 0;
            p.mask = p.pending_mask;
            if (was && !(p.mask & 0x18)) {
                // Rendering stopped: the address bus goes back to v.
                if (p.want_a12 && !in_vblank_lines(p)) ppu_a12(n, p.clock, (p.v & 0x1000) != 0);
                if (p.mmc5) mmc5_vblank(n);
            }
        }
        if (p.clock >= p.pending_v_at) {
            p.pending_v_at = NEVER;
            p.v = p.pending_v;
            bool idle = in_vblank_lines(p) || !(p.mask & 0x18);
            if (idle && p.want_a12) ppu_a12(n, p.clock, (p.v & 0x1000) != 0);
        }
        u32 d0 = (u32)(p.clock - p.line_start);
        u32 len = 341;
        // Odd frames drop the last dot of the pre-render line while rendering.
        if (p.scanline == PRE && !(p.frame & 1) && (p.mask & 0x18)) len = 340;
        u64 e64 = min64(target - p.line_start, len);
        if (p.pending_v_at != NEVER) e64 = min64(e64, p.pending_v_at - p.line_start);
        if (p.mask_at != NEVER) e64 = min64(e64, p.mask_at - p.line_start);
        u32 end = (u32)e64;
        // The skip is decided at dot 339: stop there first, the answer may change.
        if (p.scanline == PRE && d0 < 339 && end > 339) end = 339;
        if (end <= d0) end = d0 + 1;
        run_segment(n, d0, end);
        p.clock = p.line_start + end;
        if (end >= len) {
            p.line_start += end;
            p.scanline = p.scanline == PRE ? 0 : p.scanline + 1;
        }
    }
    if (p.clock >= p.next_sync) ppu_schedule(n);
}

// Clock value once (line, dot) has been executed; never an overestimate.
MT u64 ppu_until(Ppu& p, u32 line, u32 dot) {
    u64 cur = (u64)p.scanline * 341 + (p.clock - p.line_start);
    u64 tgt = (u64)line * 341 + dot;
    u64 d = tgt >= cur ? tgt - cur : tgt + 262 * 341 - cur;
    // The path may cross the short pre-render line.
    if ((tgt < cur || p.scanline == PRE) && !(p.scanline == PRE && line == PRE && tgt >= cur) && d > 0) d--;
    return p.clock + d + 1;
}

// Decide when the CPU must next sync the PPU without being asked.
MT_COLD void ppu_schedule(Nes& n) {
    Ppu& p = n.s->ppu;
    u64 next = min64(ppu_until(p, 241, 1), ppu_until(p, 240, 0));
    // The NMI line drops when the flag clears; an edge just before must not be seen.
    if (n.s->cpu.nmi_line) next = min64(next, ppu_until(p, PRE, 1));
    // A12 can rise when a delayed $2006 write lands.
    if (p.want_a12 && p.pending_v_at != NEVER) next = min64(next, p.pending_v_at + 1);
    // A pending $2001 write can switch rendering on: reschedule once it has landed.
    if (p.mask_at != NEVER) next = min64(next, p.mask_at + 1);
    if (p.want_a12 && (p.mask & 0x18)) {
        u32 line = p.scanline;
        u32 dot = (u32)(p.clock - p.line_start);
        bool here = line < 240 || line == PRE;
        u32 nl = line == PRE ? 0 : line + 1;
        if (!(nl < 240)) nl = PRE;
        // Dots where a counted rise can happen.
        static const u32 cand[3] = {5, 261, 325};
        for (int i = 0; i < 3; i++) {
            u32 d = cand[i];
            if (here && dot <= d) next = min64(next, p.line_start + d + 1);
            else next = min64(next, ppu_until(p, nl, d));
        }
        if ((p.ctrl & 0x20) && here && dot > 261 && dot <= 317) {
            u32 d = 261 + ((dot - 261 + 7) / 8) * 8;
            next = min64(next, p.line_start + d + 1);
        }
    }
    if (p.mmc5) next = min64(next, mmc5_next_sync(n));
    p.next_sync = max64(next, p.clock + 1);
}

// Cartridge boards. One switch per entry point; the mapper number is the
// same for every console in a batch, so the switches do not diverge on GPU.
#pragma once
#include "mt.h"

// ------------------------------------------------------------- banking

MT void prg8(Nes& n, int slot, u32 bank) {  // slot 1..4 = $8000,$A000,$C000,$E000
    u32 nb = n.c->prg_size >> 13;
    n.s->prg_off[slot] = (bank % nb) << 13;
    n.s->prg_kind[slot] = PAGE_ROM;
}
MT void prg16(Nes& n, int half, u32 bank) {
    prg8(n, 1 + half * 2, bank * 2);
    prg8(n, 2 + half * 2, bank * 2 + 1);
}
MT void prg32(Nes& n, u32 bank) {
    for (int i = 0; i < 4; i++) prg8(n, 1 + i, bank * 4 + i);
}
MT u32 prg_last8(Nes& n) { return (n.c->prg_size >> 13) - 1; }
MT u32 prg_last16(Nes& n) { return (n.c->prg_size >> 14) - 1; }

// Map 8K of PRG RAM into a CPU page.
MT void ram8(Nes& n, int slot, u32 bank, u8 kind) {
    u32 nb = n.c->prg_ram_size >> 13;
    if (nb == 0) {
        n.s->prg_kind[slot] = PAGE_NONE;
        n.s->prg_off[slot] = 0;
        return;
    }
    n.s->prg_off[slot] = (bank % nb) << 13;
    n.s->prg_kind[slot] = kind;
}

MT void chr1(Nes& n, int slot, u32 bank) {
    if (n.c->chr_size) n.s->ppu.chr_map[slot] = (bank % (n.c->chr_size >> 10)) << 10;
    else n.s->ppu.chr_map[slot] = ((bank % (n.c->chr_ram_size >> 10)) << 10) | CHR_RAM;
}
MT void chr1_ram(Nes& n, int slot, u32 bank) {
    n.s->ppu.chr_map[slot] = ((bank % (n.c->chr_ram_size >> 10)) << 10) | CHR_RAM;
}
MT void chr2(Nes& n, int slot, u32 bank) {
    chr1(n, slot, bank * 2);
    chr1(n, slot + 1, bank * 2 + 1);
}
MT void chr4(Nes& n, int slot, u32 bank) {
    for (int i = 0; i < 4; i++) chr1(n, slot + i, bank * 4 + i);
}
MT void chr8(Nes& n, u32 bank) {
    for (int i = 0; i < 8; i++) chr1(n, i, bank * 8 + i);
}

MT void set_mirror(Nes& n, int m) {
    u32* t = n.s->ppu.nt_map;
    if (n.c->mirror == MIRROR_4) m = MIRROR_4;
    switch (m) {
        case MIRROR_H: t[0] = 0; t[1] = 0; t[2] = 0x400; t[3] = 0x400; break;
        case MIRROR_V: t[0] = 0; t[1] = 0x400; t[2] = 0; t[3] = 0x400; break;
        case MIRROR_S0: t[0] = t[1] = t[2] = t[3] = 0; break;
        case MIRROR_S1: t[0] = t[1] = t[2] = t[3] = 0x400; break;
        default: t[0] = 0; t[1] = 0x400; t[2] = 0x800; t[3] = 0xC00; break;
    }
}

// --------------------------------------------------------------- MMC1

MT_COLD void mmc1_update(Nes& n) {
    MapState& m = n.s->map;
    u8 ctrl = m.reg[0], chr0 = m.reg[1], chr1r = m.reg[2], prg = m.reg[3];
    static const u8 mir[4] = {MIRROR_S0, MIRROR_S1, MIRROR_V, MIRROR_H};
    set_mirror(n, mir[ctrl & 3]);
    // With 4K CHR banking the board's extra lines follow the last CHR write.
    u8 extra = (ctrl & 0x10) ? (m.latch0 ? chr1r : chr0) : chr0;
    u32 outer = (n.c->prg_size == 0x80000) ? (extra & 0x10) : 0;
    u32 b = prg & 0x0F;
    if (n.c->mapper == 105) {
        // NES-EVENT: 32K banks of the first half until the lock is released,
        // then normal MMC1 banking in the second half.
        if (m.init_state < 2) {
            prg32(n, 0);
        } else if (chr0 & 0x08) {
            b = (b & 7) | 8;
            switch ((ctrl >> 2) & 3) {
                case 0: case 1: prg32(n, b >> 1); break;
                case 2: prg16(n, 0, 8); prg16(n, 1, b); break;
                default: prg16(n, 0, b); prg16(n, 1, 15); break;
            }
        } else {
            prg32(n, (chr0 >> 1) & 3);
        }
    } else {
        switch ((ctrl >> 2) & 3) {
            case 0: case 1: prg32(n, (b | outer) >> 1); break;
            case 2: prg16(n, 0, outer); prg16(n, 1, b | outer); break;
            default: prg16(n, 0, b | outer); prg16(n, 1, 0x0F | outer); break;
        }
    }
    u32 rb = 0;
    if (n.c->chr_size == 0) {
        if (n.c->prg_ram_size == 0x8000) rb = (extra >> 2) & 3;
        else if (n.c->prg_ram_size == 0x4000) rb = (extra >> 3) & 1;
    }
    ram8(n, 0, rb, (prg & 0x10) ? PAGE_NONE : PAGE_RAM);
    if (n.c->mapper == 105) {
        chr8(n, 0);
    } else if (ctrl & 0x10) {
        chr4(n, 0, chr0);
        chr4(n, 4, chr1r);
    } else {
        chr8(n, chr0 >> 1);
    }
}

MT_COLD void mmc1_write(Nes& n, u16 addr, u8 v) {
    MapState& m = n.s->map;
    u64 cyc = n.s->cpu.cyc;
    // The second write of a read-modify-write instruction is ignored.
    bool ok = cyc - m.last_write >= 2;
    m.last_write = cyc;
    if (!ok) return;
    if (v & 0x80) {
        m.shift = 0;
        m.shift_n = 0;
        m.reg[0] |= 0x0C;
        mmc1_update(n);
        return;
    }
    m.shift |= (v & 1) << m.shift_n;
    if (++m.shift_n == 5) {
        int r = (addr >> 13) & 3;
        m.reg[r] = m.shift;
        if (r == 1) m.latch0 = 0;
        if (r == 2) m.latch0 = 1;
        m.shift = 0;
        m.shift_n = 0;
        if (n.c->mapper == 105 && r == 1) {
            // Bit 4 of the first CHR register holds and resets the event timer.
            if (m.init_state == 0 && !(m.reg[1] & 0x10)) m.init_state = 1;
            else if (m.init_state == 1 && (m.reg[1] & 0x10)) m.init_state = 2;
            if (m.reg[1] & 0x10) {
                m.irq_enabled = 0;
                m.next_event = NEVER;
                set_irq(n, IRQ_MAPPER, false);
            } else if (!m.irq_enabled) {
                m.irq_enabled = 1;
                // DIP switches at their usual setting: about 6 minutes 20 s.
                m.next_event = cyc + 0x28000000ull;
            }
        }
        mmc1_update(n);
    }
}

// ------------------------------------------- MMC3 and its close relatives

// StarTropics and StarTropics II sit on the MMC6 board, which old headers also
// call mapper 4. Its $A001 has other bits than the MMC3's: read as an MMC3 it
// write-protects the save RAM and both games hang at the start.
MT bool is_mmc6(const CartInfo& c) {
    if (c.mapper != 4) return false;
    if (c.submapper == 1) return true;
    switch (c.crc) {
        case 0xE7B34C02u:
        case 0x889129CBu:
        case 0xD054FFB0u:
        case 0x33751782u:
        case 0x998422FCu:
        case 0x12863318u:
            return true;
    }
    return false;
}

MT_COLD void mmc3_update(Nes& n) {
    MapState& m = n.s->map;
    u16 id = n.c->mapper;
    u8 sel = m.cmd;
    u8* r = m.reg;
    u32 pmask = 0xFF, cmask = 0xFF, por = 0, cor = 0;
    if (id == 47) {
        pmask = 0x0F;
        cmask = 0x7F;
        por = m.block << 4;
        cor = (u32)m.block << 7;
    } else if (id == 206) {
        sel &= 0x07;
        pmask = 0x0F;
        cmask = 0x3F;
    }
    u32 last = prg_last8(n) & pmask;
    if (sel & 0x40) {
        prg8(n, 1, ((last - 1) & pmask) | por);
        prg8(n, 3, (r[6] & pmask) | por);
    } else {
        prg8(n, 1, (r[6] & pmask) | por);
        prg8(n, 3, ((last - 1) & pmask) | por);
    }
    prg8(n, 2, (r[7] & pmask) | por);
    prg8(n, 4, last | por);

    int x = (sel & 0x80) ? 4 : 0;
    u32 b[8];
    b[0 ^ x] = r[0] & 0xFE; b[1 ^ x] = r[0] | 1;
    b[2 ^ x] = r[1] & 0xFE; b[3 ^ x] = r[1] | 1;
    b[4 ^ x] = r[2]; b[5 ^ x] = r[3]; b[6 ^ x] = r[4]; b[7 ^ x] = r[5];
    for (int i = 0; i < 8; i++) {
        if (id == 119 && (b[i] & 0x40)) chr1_ram(n, i, b[i] & 0x07);
        else chr1(n, i, (b[i] & cmask) | cor);
    }
    if (id == 118) {
        // TxSROM: the top CHR bank bit picks the nametable.
        u32* t = n.s->ppu.nt_map;
        if (sel & 0x80) {
            for (int i = 0; i < 4; i++) t[i] = (r[2 + i] & 0x80) ? 0x400 : 0;
        } else {
            t[0] = t[1] = (r[0] & 0x80) ? 0x400 : 0;
            t[2] = t[3] = (r[1] & 0x80) ? 0x400 : 0;
        }
    } else if (id != 206) {
        set_mirror(n, (m.reg[8] & 1) ? MIRROR_H : MIRROR_V);
    }
    if (id == 206) {
        ram8(n, 0, 0, PAGE_NONE);
    } else {
        u8 p = m.reg[9];
        // Left open: the board's own switches and its 1 KB mirrors are not modeled.
        if (is_mmc6(*n.c)) p = 0x80;
        ram8(n, 0, 0, (p & 0x80) ? ((p & 0x40) ? PAGE_RAM_RO : PAGE_RAM) : PAGE_NONE);
    }
}

MT_COLD void mmc3_write(Nes& n, u16 addr, u8 v) {
    MapState& m = n.s->map;
    switch (addr & 0xE001) {
        case 0x8000: m.cmd = v; break;
        case 0x8001: m.reg[m.cmd & 7] = v; break;
        case 0xA000: m.reg[8] = v; break;
        case 0xA001: m.reg[9] = v; break;
        case 0xC000: m.irq_latch = v; break;
        case 0xC001: m.irq_counter = 0; m.irq_reload = 1; break;
        case 0xE000: m.irq_enabled = 0; set_irq(n, IRQ_MAPPER, false); break;
        case 0xE001: m.irq_enabled = 1; break;
    }
    if (n.c->mapper == 206 && addr >= 0xA000) return;
    mmc3_update(n);
}

// --------------------------------------------- RAMBO-1 (64) and 158

MT_COLD void rambo_update(Nes& n) {
    MapState& m = n.s->map;
    u8* r = m.reg;
    u8 sel = m.cmd;
    if (sel & 0x40) {
        prg8(n, 1, r[15]);
        prg8(n, 2, r[6]);
        prg8(n, 3, r[7]);
    } else {
        prg8(n, 1, r[6]);
        prg8(n, 2, r[7]);
        prg8(n, 3, r[15]);
    }
    prg8(n, 4, prg_last8(n));
    int x = (sel & 0x80) ? 4 : 0;
    u32 b[8];
    if (sel & 0x20) {
        b[0 ^ x] = r[0]; b[1 ^ x] = r[8]; b[2 ^ x] = r[1]; b[3 ^ x] = r[9];
    } else {
        b[0 ^ x] = r[0] & 0xFE; b[1 ^ x] = r[0] | 1; b[2 ^ x] = r[1] & 0xFE; b[3 ^ x] = r[1] | 1;
    }
    b[4 ^ x] = r[2]; b[5 ^ x] = r[3]; b[6 ^ x] = r[4]; b[7 ^ x] = r[5];
    for (int i = 0; i < 8; i++) chr1(n, i, b[i]);
    if (n.c->mapper == 158) {
        u32* t = n.s->ppu.nt_map;
        for (int i = 0; i < 4; i++) t[i] = (b[i] & 0x80) ? 0x400 : 0;
    } else {
        set_mirror(n, (m.reg[10] & 1) ? MIRROR_H : MIRROR_V);
    }
}

MT void rambo_clock(Nes& n, u8 delay) {
    MapState& m = n.s->map;
    if (m.irq_reload) {
        m.irq_counter = m.irq_latch <= 1 ? m.irq_latch + 1 : m.irq_latch + 2;
        m.irq_reload = 0;
    } else if (m.irq_counter == 0) {
        m.irq_counter = m.irq_latch + 1;
    }
    m.irq_counter--;
    if (m.irq_counter == 0 && m.irq_enabled) m.irq_delay = delay;
}

// Per-cycle part of RAMBO-1: the delayed IRQ and the CPU-cycle counter mode.
MT_COLD void rambo_run_to(Nes& n, u64 cyc) {
    MapState& m = n.s->map;
    while (m.irq_sync < cyc && (m.irq_delay || m.irq_mode)) {
        m.irq_sync++;
        if (m.irq_delay && --m.irq_delay == 0) set_irq(n, IRQ_MAPPER, true);
        if (m.irq_mode) {
            m.clock4 = (m.clock4 + 1) & 3;
            if (m.clock4 == 0) rambo_clock(n, 1);
        }
    }
    m.irq_sync = cyc;
    m.next_event = (m.irq_delay || m.irq_mode) ? cyc + 1 : NEVER;
}

MT_COLD void rambo_write(Nes& n, u16 addr, u8 v) {
    MapState& m = n.s->map;
    rambo_run_to(n, n.s->cpu.cyc);
    switch (addr & 0xE001) {
        case 0x8000: m.cmd = v; break;
        case 0x8001: m.reg[m.cmd & 15] = v; break;
        case 0xA000: m.reg[10] = v; break;
        case 0xC000: m.irq_latch = v; break;
        case 0xC001:
            m.irq_mode = v & 1;
            if (m.irq_mode) m.clock4 = 0;
            m.irq_reload = 1;
            break;
        case 0xE000: m.irq_enabled = 0; set_irq(n, IRQ_MAPPER, false); break;
        case 0xE001: m.irq_enabled = 1; break;
    }
    rambo_update(n);
    n.s->ppu.want_a12 = !m.irq_mode;
    m.next_event = (m.irq_delay || m.irq_mode) ? n.s->cpu.cyc + 1 : NEVER;
}

// ------------------------------------------------------------ MMC2 (9)

MT_COLD void mmc2_update(Nes& n) {
    MapState& m = n.s->map;
    prg8(n, 1, m.reg[0]);
    chr4(n, 0, m.latch0 ? m.reg[2] : m.reg[1]);
    chr4(n, 4, m.latch1 ? m.reg[4] : m.reg[3]);
    set_mirror(n, (m.reg[5] & 1) ? MIRROR_H : MIRROR_V);
}

// ----------------------------------------------------------- FME-7 (69)

MT void fme7_sync(Nes& n, u64 cyc) {
    MapState& m = n.s->map;
    u64 el = cyc - m.irq_sync;
    m.irq_sync = cyc;
    if ((m.reg[13] & 0x80) && el) {
        if (el > m.irq_counter && (m.reg[13] & 1)) set_irq(n, IRQ_MAPPER, true);
        m.irq_counter = (u32)((m.irq_counter - el) & 0xFFFF);
    }
    m.next_event = (m.reg[13] & 0x81) == 0x81 ? cyc + m.irq_counter + 1 : NEVER;
}

MT_COLD void fme7_update(Nes& n) {
    MapState& m = n.s->map;
    for (int i = 0; i < 8; i++) chr1(n, i, m.reg[i]);
    u8 r8 = m.reg[8];
    if (r8 & 0x40) {
        ram8(n, 0, r8 & 0x3F, (r8 & 0x80) ? PAGE_RAM : PAGE_NONE);
    } else {
        prg8(n, 0, r8 & 0x3F);
    }
    prg8(n, 1, m.reg[9]);
    prg8(n, 2, m.reg[10]);
    prg8(n, 3, m.reg[11]);
    prg8(n, 4, prg_last8(n));
    static const u8 mir[4] = {MIRROR_V, MIRROR_H, MIRROR_S0, MIRROR_S1};
    set_mirror(n, mir[m.reg[12] & 3]);
}

// -------------------------------------------------------- Sunsoft-4 (68)

MT_COLD void sun4_update(Nes& n) {
    MapState& m = n.s->map;
    for (int i = 0; i < 4; i++) chr2(n, i * 2, m.reg[i]);
    prg16(n, 0, m.reg[7] & 0x0F);
    prg16(n, 1, prg_last16(n));
    ram8(n, 0, 0, (m.reg[7] & 0x10) ? PAGE_RAM : PAGE_NONE);
    u8 mode = m.reg[6];
    static const u8 pat[4][4] = {{0, 1, 0, 1}, {0, 0, 1, 1}, {0, 0, 0, 0}, {1, 1, 1, 1}};
    u32* t = n.s->ppu.nt_map;
    u32 nb = n.c->chr_size >> 10;
    for (int i = 0; i < 4; i++) {
        u8 w = pat[mode & 3][i];
        if ((mode & 0x10) && nb) t[i] = NT_CHR_ROM | (((u32)(m.reg[4 + w] | 0x80) % nb) << 10);
        else t[i] = w ? 0x400 : 0;
    }
}

// ----------------------------------------------------------------- MMC5

enum {
    M5_PRG_MODE = 0, M5_CHR_MODE, M5_PROT1, M5_PROT2, M5_EX_MODE, M5_NT, M5_FILL_TILE, M5_FILL_COL,
    M5_PRG0, /* $5113..$5117 = 8..12 */
    M5_CHR_HI = 13, M5_IRQ_TARGET, M5_IRQ_EN, M5_IRQ_PENDING, M5_IN_FRAME, M5_LINE, M5_MUL_A, M5_MUL_B,
    M5_CHR = 24 /* 12 regs, two bytes each */
};

MT u32 m5_chr(MapState& m, int i) { return m.m5[M5_CHR + i * 2] | (m.m5[M5_CHR + i * 2 + 1] << 8); }

MT void m5_prg_page(Nes& n, int slot, u8 v, bool rom_only) {
    if (rom_only || (v & 0x80)) {
        prg8(n, slot, v & 0x7F);
    } else {
        u8* r = n.s->map.m5;
        bool w = (r[M5_PROT1] & 3) == 2 && (r[M5_PROT2] & 3) == 1;
        ram8(n, slot, v & 7, w ? PAGE_RAM : PAGE_RAM_RO);
    }
}

MT_COLD void mmc5_update(Nes& n) {
    MapState& m = n.s->map;
    u8* r = m.m5;
    bool w = (r[M5_PROT1] & 3) == 2 && (r[M5_PROT2] & 3) == 1;
    ram8(n, 0, r[M5_PRG0] & 7, w ? PAGE_RAM : PAGE_RAM_RO);
    u8 p4 = r[M5_PRG0 + 1], p5 = r[M5_PRG0 + 2], p6 = r[M5_PRG0 + 3], p7 = r[M5_PRG0 + 4];
    switch (r[M5_PRG_MODE] & 3) {
        case 0:
            for (int i = 0; i < 4; i++) m5_prg_page(n, 1 + i, (p7 & 0x7C) | i | 0x80, true);
            break;
        case 1:
            m5_prg_page(n, 1, p5 & 0xFE, false);
            m5_prg_page(n, 2, p5 | 1, false);
            m5_prg_page(n, 3, p7 & 0xFE, true);
            m5_prg_page(n, 4, p7 | 1, true);
            break;
        case 2:
            m5_prg_page(n, 1, p5 & 0xFE, false);
            m5_prg_page(n, 2, p5 | 1, false);
            m5_prg_page(n, 3, p6, false);
            m5_prg_page(n, 4, p7, true);
            break;
        default:
            m5_prg_page(n, 1, p4, false);
            m5_prg_page(n, 2, p5, false);
            m5_prg_page(n, 3, p6, false);
            m5_prg_page(n, 4, p7, true);
            break;
    }
    // CHR: set A (sprites) from $5120-7, set B (background) from $5128-B.
    Ppu& p = n.s->ppu;
    u32 nb = n.c->chr_size ? (n.c->chr_size >> 10) : (n.c->chr_ram_size >> 10);
    u32 flag = n.c->chr_size ? 0 : CHR_RAM;
    int mode = r[M5_CHR_MODE] & 3;
    for (int i = 0; i < 8; i++) {
        u32 a, b;
        switch (mode) {
            case 0: a = m5_chr(m, 7) * 8 + i; b = m5_chr(m, 11) * 8 + i; break;
            case 1: a = m5_chr(m, i < 4 ? 3 : 7) * 4 + (i & 3); b = m5_chr(m, 11) * 4 + (i & 3); break;
            case 2: a = m5_chr(m, (i | 1)) * 2 + (i & 1); b = m5_chr(m, (i & 2) ? 11 : 9) * 2 + (i & 1); break;
            default: a = m5_chr(m, i); b = m5_chr(m, 8 + (i & 3)); break;
        }
        p.chr_map[i] = ((a % nb) << 10) | flag;
        p.chr_map_b[i] = ((b % nb) << 10) | flag;
    }
    for (int i = 0; i < 4; i++) {
        switch ((r[M5_NT] >> (i * 2)) & 3) {
            case 0: p.nt_map[i] = 0; break;
            case 1: p.nt_map[i] = 0x400; break;
            case 2: p.nt_map[i] = NT_EXRAM; break;
            default: p.nt_map[i] = NT_FILL; break;
        }
    }
}

MT u8 mmc5_nt_read(Nes& n, u32 kind, u16 addr) {
    MapState& m = n.s->map;
    if (kind == NT_EXRAM) return (m.m5[M5_EX_MODE] & 2) ? 0 : m.exram[addr & 0x3FF];
    if ((addr & 0x3FF) >= 0x3C0) return (m.m5[M5_FILL_COL] & 3) * 0x55;
    return m.m5[M5_FILL_TILE];
}

MT void mmc5_nt_write(Nes& n, u32 kind, u16 addr, u8 v) {
    MapState& m = n.s->map;
    if (kind == NT_EXRAM && !(m.m5[M5_EX_MODE] & 2)) m.exram[addr & 0x3FF] = v;
}

MT_COLD void mmc5_fetch_tile(Nes& n, u16 v, u8& pal, u8& lo, u8& hi) {
    MapState& m = n.s->map;
    Ppu& p = n.s->ppu;
    u8 tile = nt_read(n, 0x2000 | (v & 0x0FFF));
    u16 a = ((p.ctrl & 0x10) << 8) | (tile << 4) | ((v >> 12) & 7);
    if ((m.m5[M5_EX_MODE] & 3) == 1 && n.c->chr_size) {
        // Extended attributes: every tile has its own palette and 4K CHR bank.
        u8 ex = m.exram[v & 0x3FF];
        pal = ex >> 6;
        u32 bank = ((ex & 0x3F) | ((u32)m.m5[M5_CHR_HI] << 6)) % (n.c->chr_size >> 12);
        u32 o = (bank << 12) | (a & 0xFFF);
        lo = n.chr[o];
        hi = n.chr[o + 8];
    } else {
        u8 at = nt_read(n, 0x23C0 | (v & 0x0C00) | ((v >> 4) & 0x38) | ((v >> 2) & 0x07));
        pal = (at >> (((v >> 4) & 4) | (v & 2))) & 3;
        lo = chr_read_bg(n, a);
        hi = chr_read_bg(n, a + 8);
    }
}

// Scanline detection: the board sees the start of each visible line at dot 3.
MT_COLD void mmc5_line(Nes& n, u32 d0, u32 d1) {
    if (!(d0 <= 3 && 3 < d1) || n.s->ppu.scanline >= 240) return;
    u8* r = n.s->map.m5;
    if (!r[M5_IN_FRAME]) {
        r[M5_IN_FRAME] = 1;
        r[M5_LINE] = 0;
        r[M5_IRQ_PENDING] = 0;
        set_irq(n, IRQ_MAPPER, false);
    } else {
        r[M5_LINE]++;
        if (r[M5_LINE] == r[M5_IRQ_TARGET] && r[M5_IRQ_TARGET] != 0) {
            r[M5_IRQ_PENDING] = 1;
            if (r[M5_IRQ_EN]) set_irq(n, IRQ_MAPPER, true);
        }
    }
}

MT void mmc5_vblank(Nes& n) { n.s->map.m5[M5_IN_FRAME] = 0; }

MT u64 mmc5_next_sync(Nes& n) {
    Ppu& p = n.s->ppu;
    if (!(p.mask & 0x18)) return NEVER;
    u32 dot = (u32)(p.clock - p.line_start);
    if (p.scanline < 240 && dot <= 3) return p.line_start + 4;
    u32 nl = p.scanline == PRE ? 0 : p.scanline + 1;
    if (nl >= 240) nl = 0;
    return ppu_until(p, nl, 3);
}

MT_COLD void mmc5_write(Nes& n, u16 addr, u8 v) {
    MapState& m = n.s->map;
    u8* r = m.m5;
    if (addr >= 0x5C00 && addr < 0x6000) {
        int mode = r[M5_EX_MODE] & 3;
        if (mode == 2) m.exram[addr & 0x3FF] = v;
        else if (mode != 3) m.exram[addr & 0x3FF] = r[M5_IN_FRAME] ? v : 0;
        return;
    }
    if (addr >= 0x6000) return;
    if (addr >= 0x5120 && addr <= 0x512B) {
        int i = addr - 0x5120;
        r[M5_CHR + i * 2] = v;
        r[M5_CHR + i * 2 + 1] = r[M5_CHR_HI] & 3;
        n.s->ppu.chr_last_b = i >= 8;
        mmc5_update(n);
        return;
    }
    switch (addr) {
        case 0x5100: r[M5_PRG_MODE] = v; break;
        case 0x5101: r[M5_CHR_MODE] = v; break;
        case 0x5102: r[M5_PROT1] = v; break;
        case 0x5103: r[M5_PROT2] = v; break;
        case 0x5104: r[M5_EX_MODE] = v; break;
        case 0x5105: r[M5_NT] = v; break;
        case 0x5106: r[M5_FILL_TILE] = v; break;
        case 0x5107: r[M5_FILL_COL] = v; break;
        case 0x5113: case 0x5114: case 0x5115: case 0x5116: case 0x5117: r[M5_PRG0 + addr - 0x5113] = v; break;
        case 0x5130: r[M5_CHR_HI] = v & 3; break;
        case 0x5203: r[M5_IRQ_TARGET] = v; break;
        case 0x5204:
            r[M5_IRQ_EN] = v >> 7;
            set_irq(n, IRQ_MAPPER, r[M5_IRQ_EN] && r[M5_IRQ_PENDING]);
            break;
        case 0x5205: r[M5_MUL_A] = v; break;
        case 0x5206: r[M5_MUL_B] = v; break;
        default: return;
    }
    mmc5_update(n);
}

// ------------------------------------------------------------ dispatch

MT bool mapper_is_mmc3(u16 id) { return id == 4 || id == 47 || id == 118 || id == 119 || id == 206; }

MT_COLD void mapper_init(Nes& n) {
    State& s = *n.s;
    MapState& m = s.map;
    u16 id = n.c->mapper;
    m.next_event = NEVER;
    m.irq_sync = s.cpu.cyc;
    for (int i = 0; i < 5; i++) {
        s.prg_kind[i] = PAGE_NONE;
        s.prg_off[i] = 0;
    }
    s.ppu.want_a12 = s.ppu.want_fetch = s.ppu.mmc5 = 0;
    set_mirror(n, n.c->mirror);
    ram8(n, 0, 0, PAGE_RAM);
    prg16(n, 0, 0);
    prg16(n, 1, prg_last16(n));
    chr8(n, 0);
    for (int i = 0; i < 8; i++) s.ppu.chr_map_b[i] = s.ppu.chr_map[i];
    switch (id) {
        case 1: case 105:
            m.reg[0] = 0x0C;
            m.reg[1] = m.reg[2] = m.reg[3] = 0;
            m.shift = m.shift_n = 0;
            m.init_state = 0;
            if (id == 105) m.reg[1] = 0x10;
            mmc1_update(n);
            break;
        case 4: case 47: case 118: case 119: case 206:
            m.cmd = 0;
            m.reg[0] = 0; m.reg[1] = 2; m.reg[2] = 4; m.reg[3] = 5; m.reg[4] = 6; m.reg[5] = 7;
            m.reg[6] = 0; m.reg[7] = 1;
            m.reg[8] = n.c->mirror == MIRROR_H ? 1 : 0;
            m.reg[9] = 0x80;
            m.block = 0;
            s.ppu.want_a12 = id != 206;
            mmc3_update(n);
            break;
        case 5:
            s.ppu.mmc5 = 1;
            m.m5[M5_PRG_MODE] = 3;
            m.m5[M5_CHR_MODE] = 3;
            m.m5[M5_PRG0 + 4] = 0xFF;
            m.m5[M5_PRG0 + 1] = m.m5[M5_PRG0 + 2] = m.m5[M5_PRG0 + 3] = 0xFF;
            mmc5_update(n);
            break;
        case 7: prg32(n, 0); set_mirror(n, MIRROR_S0); break;
        case 9:
            m.latch0 = m.latch1 = 1;
            prg8(n, 2, prg_last8(n) - 2);
            prg8(n, 3, prg_last8(n) - 1);
            prg8(n, 4, prg_last8(n));
            s.ppu.want_fetch = 1;
            mmc2_update(n);
            break;
        case 11: case 144: case 34: case 241: case 66: case 79: case 113: case 41: case 234: case 228:
            prg32(n, 0);
            break;
        case 13: chr4(n, 0, 0); chr4(n, 4, 0); break;
        case 64: case 158:
            m.reg[15] = 0;
            s.ppu.want_a12 = 1;
            rambo_update(n);
            break;
        case 68: sun4_update(n); break;
        case 69: fme7_update(n); break;
        case 232: prg16(n, 0, 0); prg16(n, 1, 3); break;
        default: break;
    }
}

MT_COLD void mapper_write(Nes& n, u16 addr, u8 v) {
    MapState& m = n.s->map;
    u16 id = n.c->mapper;
    if (id == 0) return;
    if (addr < 0x8000) {
        // Only a few boards have registers below $8000.
        switch (id) {
            case 5: break;
            case 34: if (addr < 0x7FFD || !n.c->chr_size) return; break;
            case 41: if (addr < 0x6000 || addr > 0x67FF) return; break;
            case 47: if (addr < 0x6000 || !(m.reg[9] & 0x80) || (m.reg[9] & 0x40)) return; break;
            case 79: case 113: if (addr < 0x4100 || addr >= 0x6000 || !(addr & 0x100)) return; break;
            default: return;
        }
    } else if (id == 79 || id == 113) {
        return;  // these boards only listen at $4100-$5FFF
    }
    // Bank changes take effect from this dot on.
    ppu_run_to(n, ppu_now(n));
    switch (id) {
        case 1: case 105: mmc1_write(n, addr, v); break;
        case 2: prg16(n, 0, v); break;
        case 3:
            // CNROM has bus conflicts; Cybernoid needs them (NES 2.0 submapper 2,
            // or its checksum).
            if (n.c->submapper == 2 || n.c->crc == 0xAC8DCDEAu) v &= bus_peek(n, addr);
            chr8(n, v);
            break;
        case 4: case 118: case 119: case 206: mmc3_write(n, addr, v); break;
        case 47:
            if (addr < 0x8000) {
                m.block = v & 1;
                mmc3_update(n);
            } else {
                mmc3_write(n, addr, v);
            }
            break;
        case 5: mmc5_write(n, addr, v); break;
        case 7: prg32(n, v & 0x0F); set_mirror(n, (v & 0x10) ? MIRROR_S1 : MIRROR_S0); break;
        case 8: prg16(n, 0, v >> 3); chr8(n, v & 7); break;
        case 9:
            switch (addr & 0xF000) {
                case 0xA000: m.reg[0] = v & 0x0F; break;
                case 0xB000: m.reg[1] = v & 0x1F; break;
                case 0xC000: m.reg[2] = v & 0x1F; break;
                case 0xD000: m.reg[3] = v & 0x1F; break;
                case 0xE000: m.reg[4] = v & 0x1F; break;
                case 0xF000: m.reg[5] = v & 1; break;
            }
            mmc2_update(n);
            break;
        case 11: prg32(n, v & 3); chr8(n, v >> 4); break;
        case 144:
            if (addr == 0x8000) break;
            v &= bus_peek(n, addr) | 1;
            prg32(n, v & 3);
            chr8(n, v >> 4);
            break;
        case 13: chr4(n, 4, v & 3); break;
        case 34:
            if (!n.c->chr_size) {
                prg32(n, v);
            } else if (addr == 0x7FFD) {
                prg32(n, v & 1);
            } else if (addr == 0x7FFE) {
                chr4(n, 0, v & 0x0F);
            } else if (addr == 0x7FFF) {
                chr4(n, 4, v & 0x0F);
            }
            break;
        case 241: prg32(n, v); break;
        case 41:
            if (addr < 0x8000) {
                m.reg[0] = addr & 0x3F;
                prg32(n, addr & 7);
                set_mirror(n, (addr & 0x20) ? MIRROR_H : MIRROR_V);
            } else if (m.reg[0] & 4) {
                m.reg[1] = v & 3;
            }
            chr8(n, ((m.reg[0] >> 1) & 0x0C) | m.reg[1]);
            break;
        case 64: case 158: rambo_write(n, addr, v); break;
        case 66: prg32(n, (v >> 4) & 3); chr8(n, v & 3); break;
        case 68: {
            int r = (addr >> 12) & 7;
            m.reg[r] = v;
            sun4_update(n);
        } break;
        case 69:
            if ((addr & 0xE000) == 0x8000) {
                m.cmd = v & 0x0F;
            } else if ((addr & 0xE000) == 0xA000) {
                fme7_sync(n, n.s->cpu.cyc);
                if (m.cmd == 13) {
                    m.reg[13] = v;
                    set_irq(n, IRQ_MAPPER, false);
                } else if (m.cmd == 14) {
                    m.irq_counter = (m.irq_counter & 0xFF00) | v;
                } else if (m.cmd == 15) {
                    m.irq_counter = (m.irq_counter & 0x00FF) | (v << 8);
                } else {
                    m.reg[m.cmd] = v;
                    fme7_update(n);
                }
                fme7_sync(n, n.s->cpu.cyc);
            }
            break;
        case 71:
            if (addr >= 0xC000) prg16(n, 0, v);
            else if ((addr & 0xF000) == 0x9000) set_mirror(n, (v & 0x10) ? MIRROR_S1 : MIRROR_S0);
            break;
        case 79: prg32(n, (v >> 3) & 1); chr8(n, v & 7); break;
        case 113:
            prg32(n, (v >> 3) & 7);
            chr8(n, (v & 7) | ((v >> 3) & 8));
            set_mirror(n, (v & 0x80) ? MIRROR_V : MIRROR_H);
            break;
        case 228: {
            u32 chip = (addr >> 11) & 3;
            if (chip == 3) chip = 2;
            u32 page = ((addr >> 6) & 0x1F) | (chip << 5);
            if (addr & 0x20) {
                prg16(n, 0, page);
                prg16(n, 1, page);
            } else {
                prg16(n, 0, page & ~1u);
                prg16(n, 1, page | 1);
            }
            chr8(n, ((addr & 0x0F) << 2) | (v & 3));
            set_mirror(n, (addr & 0x2000) ? MIRROR_H : MIRROR_V);
        } break;
        case 232:
            if (addr >= 0xC000) m.reg[1] = v & 3;
            else m.reg[0] = (v >> 3) & 3;
            prg16(n, 0, (m.reg[0] << 2) | m.reg[1]);
            prg16(n, 1, (m.reg[0] << 2) | 3);
            break;
        case 234:
            v &= bus_peek(n, addr);
            if (addr >= 0xFF80 && addr <= 0xFF9F) {
                if (!(m.reg[0] & 0x3F)) m.reg[0] = v;
            } else if (addr >= 0xFFE8 && addr <= 0xFFF7) {
                m.reg[1] = v;
            } else {
                break;
            }
            if (m.reg[0] & 0x40) {
                prg32(n, (m.reg[0] & 0x0E) | (m.reg[1] & 1));
                chr8(n, ((m.reg[0] << 2) & 0x38) | ((m.reg[1] >> 4) & 7));
            } else {
                prg32(n, m.reg[0] & 0x0F);
                chr8(n, ((m.reg[0] << 2) & 0x3C) | ((m.reg[1] >> 4) & 3));
            }
            set_mirror(n, (m.reg[0] & 0x80) ? MIRROR_H : MIRROR_V);
            break;
        default: break;
    }
    ppu_schedule(n);
    resched(n);
}

// Reads at $6000-$7FFF that a board overrides. Returns false for the default page.
MT bool mapper_read_6000(Nes& n, u16 addr, u8& out) {
    (void)n; (void)addr; (void)out;
    return false;
}

// Reads at $4020-$5FFF.
MT_COLD u8 mapper_read_low(Nes& n, u16 addr) {
    MapState& m = n.s->map;
    if (n.c->mapper == 5) {
        u8* r = m.m5;
        if (addr >= 0x5C00) {
            if ((r[M5_EX_MODE] & 3) >= 2) return m.exram[addr & 0x3FF];
            return n.s->cpu.open_bus;
        }
        switch (addr) {
            case 0x5204: {
                ppu_run_to(n, ppu_now(n));
                u8 v = (r[M5_IRQ_PENDING] << 7) | (r[M5_IN_FRAME] << 6);
                r[M5_IRQ_PENDING] = 0;
                set_irq(n, IRQ_MAPPER, false);
                return v;
            }
            case 0x5205: return (u8)(r[M5_MUL_A] * r[M5_MUL_B]);
            case 0x5206: return (u8)((r[M5_MUL_A] * r[M5_MUL_B]) >> 8);
            default: break;
        }
    }
    return n.s->cpu.open_bus;
}

MT_COLD void mapper_a12_rise(Nes& n) {
    MapState& m = n.s->map;
    u16 id = n.c->mapper;
    if (id == 64 || id == 158) {
        if (!m.irq_mode) {
            rambo_clock(n, 2);
            // The delayed IRQ is counted in CPU cycles from the cycle this dot falls in.
            m.irq_sync = n.s->ppu.clock / 3;
            m.next_event = m.irq_delay ? m.irq_sync + 1 : NEVER;
        }
        return;
    }
    if (m.irq_counter == 0 || m.irq_reload) m.irq_counter = m.irq_latch;
    else m.irq_counter--;
    if (m.irq_counter == 0 && m.irq_enabled) set_irq(n, IRQ_MAPPER, true);
    m.irq_reload = 0;
}

// A pattern byte was fetched at `addr` (boards that latch on tile numbers).
MT_COLD void mapper_chr_fetched(Nes& n, u16 addr) {
    MapState& m = n.s->map;
    if (n.c->mapper != 9) return;
    u8 l0 = m.latch0, l1 = m.latch1;
    if (addr == 0x0FD8) l0 = 0;
    else if (addr == 0x0FE8) l0 = 1;
    else if (addr >= 0x1FD8 && addr <= 0x1FDF) l1 = 0;
    else if (addr >= 0x1FE8 && addr <= 0x1FEF) l1 = 1;
    if (l0 != m.latch0 || l1 != m.latch1) {
        m.latch0 = l0;
        m.latch1 = l1;
        mmc2_update(n);
    }
}

// Mapper events timed in CPU cycles.
MT_COLD void mapper_run_to(Nes& n, u64 cyc) {
    MapState& m = n.s->map;
    switch (n.c->mapper) {
        case 64: case 158: rambo_run_to(n, cyc); break;
        case 69: fme7_sync(n, cyc); break;
        case 105:
            if (m.irq_enabled) set_irq(n, IRQ_MAPPER, true);
            m.next_event = NEVER;
            break;
        default: m.next_event = NEVER; break;
    }
}

// APU, as far as the CPU can observe it: the frame sequencer and its IRQ,
// length counters ($4015), and the DMC with its DMA fetches and IRQ. No sound
// is synthesised. Everything is event-driven on the CPU cycle counter.
#pragma once
#include "mt.h"

MT void apu_schedule(Nes& n) {
    Apu& a = n.s->apu;
    static const u32 steps[2][6] = {{7457, 14913, 22371, 29828, 29829, 29830}, {7457, 14913, 22371, 29829, 37281, 37282}};
    u64 next = a.fc_base + steps[a.fc_mode][a.fc_step];
    next = min64(next, a.fc_write_at);
    next = min64(next, a.len_at);
    next = min64(next, a.dmc_next);
    next = min64(next, a.dmc_start_at);
    a.next_event = next;
}

MT_COLD void apu_reset(Nes& n, bool soft) {
    Apu& a = n.s->apu;
    u64 cyc = n.s->cpu.cyc;
    // Reset behaves like a write of $00 (or the old mode) to $4017.
    a.fc_new = soft && a.fc_mode ? 0x80 : 0x00;
    a.fc_pending = 1;
    a.fc_write_at = cyc + 3;
    a.fc_inhibit = 0;
    a.fc_block = NEVER;
    a.fc_base = cyc;
    a.fc_step = 0;
    if (!soft) a.fc_mode = 0;
    a.len_at = NEVER;
    for (int i = 0; i < 4; i++) {
        a.enabled[i] = 0;
        if (!(soft && i == 2)) a.len[i] = 0;
        a.len_reload[i] = 0;
        a.halt[i] = a.new_halt[i] = 0;
    }
    a.dmc_period = 428;
    a.dmc_next = cyc + 428;
    a.dmc_start_at = NEVER;
    a.dmc_irq_en = a.dmc_loop = 0;
    a.dmc_buf_empty = 1;
    a.dmc_silence = 1;
    a.dmc_bits = 8;
    a.dmc_bytes = 0;
    a.dmc_shift = 0;
    a.dmc_addr = 0;
    a.dmc_sample_addr = 0xC000;
    a.dmc_sample_len = 1;
    if (!soft) a.dmc_level = 0;
    n.s->cpu.irq_line &= ~(IRQ_FRAME | IRQ_DMC);
    apu_schedule(n);
}

MT void apu_half_frame(Apu& a) {
    for (int i = 0; i < 4; i++)
        if (a.len[i] > 0 && !a.halt[i]) a.len[i]--;
}

MT void dmc_request(Nes& n) {
    Apu& a = n.s->apu;
    if (a.dmc_buf_empty && a.dmc_bytes > 0) {
        Cpu& c = n.s->cpu;
        c.dmc_dma = 1;
        c.need_dummy_read = 1;
        c.need_halt = 1;
    }
}

MT void dmc_init_sample(Apu& a) {
    a.dmc_addr = a.dmc_sample_addr;
    a.dmc_bytes = a.dmc_sample_len;
}

// The byte the DMA fetched arrives.
MT void dmc_fill(Nes& n, u8 v) {
    Apu& a = n.s->apu;
    if (a.dmc_bytes > 0) {
        a.dmc_buf = v;
        a.dmc_buf_empty = 0;
        a.dmc_addr = a.dmc_addr == 0xFFFF ? 0x8000 : a.dmc_addr + 1;
        if (--a.dmc_bytes == 0) {
            if (a.dmc_loop) dmc_init_sample(a);
            else if (a.dmc_irq_en) set_irq(n, IRQ_DMC, true);
        }
    }
}

// Process everything scheduled up to and including CPU cycle `cyc`.
MT_COLD void apu_run_to(Nes& n, u64 cyc) {
    Apu& a = n.s->apu;
    static const u32 steps[2][6] = {{7457, 14913, 22371, 29828, 29829, 29830}, {7457, 14913, 22371, 29829, 37281, 37282}};
    // 1 = quarter frame, 2 = half frame (which also does the quarter work)
    static const u8 kind[2][6] = {{1, 2, 1, 0, 2, 0}, {1, 2, 1, 0, 2, 0}};
    while (a.next_event <= cyc) {
        u64 t = a.next_event;
        // Order within one cycle: sequencer step, delayed $4017 write,
        // pending length reloads, DMC.
        if (a.fc_base + steps[a.fc_mode][a.fc_step] == t) {
            if (!a.fc_inhibit && a.fc_mode == 0 && a.fc_step >= 3) set_irq(n, IRQ_FRAME, true);
            u8 k = kind[a.fc_mode][a.fc_step];
            if (k != 0 && a.fc_block != t) {
                if (k == 2) apu_half_frame(a);
                a.fc_block = t + 1;
            }
            if (++a.fc_step == 6) {
                a.fc_step = 0;
                a.fc_base = t;
            }
        }
        if (a.fc_write_at == t) {
            a.fc_write_at = NEVER;
            a.fc_pending = 0;
            a.fc_mode = a.fc_new >> 7;
            a.fc_step = 0;
            a.fc_base = t;
            if (a.fc_mode && a.fc_block != t) {
                apu_half_frame(a);
                a.fc_block = t + 1;
            }
        }
        if (a.len_at == t) {
            a.len_at = NEVER;
            for (int i = 0; i < 4; i++) {
                if (a.len_reload[i]) {
                    if (a.len[i] == a.len_prev[i]) a.len[i] = a.len_reload[i];
                    a.len_reload[i] = 0;
                }
                a.halt[i] = a.new_halt[i];
            }
        }
        if (a.dmc_start_at == t) {
            a.dmc_start_at = NEVER;
            dmc_request(n);
        }
        if (a.dmc_next == t) {
            a.dmc_next = t + a.dmc_period;
            if (!a.dmc_silence) {
                if (a.dmc_shift & 1) {
                    if (a.dmc_level <= 125) a.dmc_level += 2;
                } else if (a.dmc_level >= 2) {
                    a.dmc_level -= 2;
                }
            }
            a.dmc_shift >>= 1;
            if (--a.dmc_bits == 0) {
                a.dmc_bits = 8;
                if (a.dmc_buf_empty) {
                    a.dmc_silence = 1;
                } else {
                    a.dmc_silence = 0;
                    a.dmc_shift = a.dmc_buf;
                    a.dmc_buf_empty = 1;
                    dmc_request(n);
                }
            }
        }
        apu_schedule(n);
    }
}

MT_COLD u8 apu_read_status(Nes& n) {
    apu_run_to(n, n.s->cpu.cyc);
    Apu& a = n.s->apu;
    Cpu& c = n.s->cpu;
    u8 v = (c.open_bus & 0x20);
    for (int i = 0; i < 4; i++)
        if (a.len[i] > 0) v |= 1 << i;
    if (a.dmc_bytes > 0) v |= 0x10;
    if (c.irq_line & IRQ_FRAME) v |= 0x40;
    if (c.irq_line & IRQ_DMC) v |= 0x80;
    c.irq_line &= ~IRQ_FRAME;
    return v;
}

MT void apu_len_write(Nes& n, int ch, u8 v) {
    Apu& a = n.s->apu;
    static const u8 len_table[32] = {10, 254, 20, 2,  40, 4,  80, 6,  160, 8,  60, 10, 14, 12, 26, 14,
                              12, 16,  24, 18, 48, 20, 96, 22, 192, 24, 72, 26, 16, 28, 32, 30};
    if (a.enabled[ch]) {
        a.len_reload[ch] = len_table[v >> 3];
        a.len_prev[ch] = a.len[ch];
        a.len_at = n.s->cpu.cyc + 1;
    }
}

MT_COLD void apu_write(Nes& n, u16 addr, u8 v) {
    Apu& a = n.s->apu;
    Cpu& c = n.s->cpu;
    apu_run_to(n, c.cyc);
    switch (addr) {
        case 0x4000: a.new_halt[0] = (v >> 5) & 1; a.len_at = c.cyc + 1; break;
        case 0x4004: a.new_halt[1] = (v >> 5) & 1; a.len_at = c.cyc + 1; break;
        case 0x4008: a.new_halt[2] = v >> 7; a.len_at = c.cyc + 1; break;
        case 0x400C: a.new_halt[3] = (v >> 5) & 1; a.len_at = c.cyc + 1; break;
        case 0x4003: apu_len_write(n, 0, v); break;
        case 0x4007: apu_len_write(n, 1, v); break;
        case 0x400B: apu_len_write(n, 2, v); break;
        case 0x400F: apu_len_write(n, 3, v); break;
        case 0x4010: {
            static const u16 rates[16] = {428, 380, 340, 320, 286, 254, 226, 214, 190, 160, 142, 128, 106, 84, 72, 54};
            a.dmc_irq_en = v >> 7;
            a.dmc_loop = (v >> 6) & 1;
            a.dmc_period = rates[v & 15];
            if (!a.dmc_irq_en) c.irq_line &= ~IRQ_DMC;
        } break;
        case 0x4011: a.dmc_level = v & 0x7F; break;
        case 0x4012: a.dmc_sample_addr = 0xC000 | (v << 6); break;
        case 0x4013: a.dmc_sample_len = (v << 4) | 1; break;
        case 0x4015:
            c.irq_line &= ~IRQ_DMC;
            for (int i = 0; i < 4; i++) {
                a.enabled[i] = (v >> i) & 1;
                if (!a.enabled[i]) a.len[i] = 0;
            }
            if (!(v & 0x10)) {
                a.dmc_bytes = 0;
            } else if (a.dmc_bytes == 0) {
                dmc_init_sample(a);
                // The fetch starts 2 or 3 cycles later depending on cycle parity.
                a.dmc_start_at = c.cyc + (((c.cyc - 1) & 1) == 0 ? 2 : 3);
            }
            break;
        case 0x4017:
            a.fc_new = v;
            a.fc_pending = 1;
            a.fc_write_at = c.cyc + (((c.cyc - 1) & 1) ? 4 : 3);
            a.fc_inhibit = (v >> 6) & 1;
            if (a.fc_inhibit) c.irq_line &= ~IRQ_FRAME;
            break;
        default: break;
    }
    apu_schedule(n);
    resched(n);
}

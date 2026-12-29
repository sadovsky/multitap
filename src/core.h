// CPU, bus, DMA and the frame loop.
#pragma once
#include "mt.h"

#define FN 0x80
#define FV 0x40
#define FR 0x20
#define FB 0x10
#define FD 0x08
#define FI 0x04
#define FZ 0x02
#define FC 0x01

// The hot loop keeps the CPU registers in a local `Cpu` (machine registers on
// the GPU, not global memory). Anything rare is a real function working on
// the State; the h_* wrappers write the local copy back around such calls.

// ---------------------------------------------------------------- events

MT_COLD void run_events(Nes& n) {
#ifdef MT_STATS
    g_ev++;
#endif
    State& s = *n.s;
    u64 cyc = s.cpu.cyc;
    if (3 * cyc + 2 >= s.ppu.next_sync) ppu_run_to(n, 3 * cyc + 2);
    if (cyc >= s.apu.next_event) apu_run_to(n, cyc);
    if (cyc >= s.map.next_event) mapper_run_to(n, cyc);
    resched(n);
}

MT void end_cycle(Nes& n, Cpu& c) {
    if (c.cyc >= c.next_event) {
        n.s->cpu = c;
        run_events(n);
        c = n.s->cpu;
    }
    c.prev_need_nmi = c.need_nmi;
    c.need_nmi |= (u8)(!c.prev_nmi_line & c.nmi_line);
    c.prev_nmi_line = c.nmi_line;
    c.prev_run_irq = c.run_irq;
    c.run_irq = c.irq_line != 0 && !(c.p & FI);
}

// ------------------------------------------------------------------- bus

MT u8 read_page(Nes& n, int i, u16 addr) {
    State& s = *n.s;
    u32 o = s.prg_off[i] + (addr & 0x1FFF);
    switch (s.prg_kind[i]) {
        case PAGE_ROM: return n.prg[o];
        case PAGE_RAM:
        case PAGE_RAM_RO: return n.prg_ram[o];
        default: return s.cpu.open_bus;
    }
}

// Everything that is not RAM or ROM. Works on the State's copy of the CPU.
MT_COLD u8 bus_read_io(Nes& n, u16 addr) {
#ifdef MT_STATS
    g_io_r++;
#endif
    State& s = *n.s;
    u8 v;
    if (addr < 0x4000) {
        v = ppu_read_reg(n, addr & 7);
    } else if (addr < 0x4020) {
        if (addr == 0x4015) return apu_read_status(n);  // does not drive the data bus
        if (addr == 0x4016 || addr == 0x4017) {
            int i = addr & 1;
            Pads& p = s.pads;
            p.polled = 1;
            if (p.strobe) p.shift[i] = pad_now(n, i);
            u8 bit = p.shift[i] >> 7;
#ifdef MT_PAD_LOG
            if (s.ppu.frame >= MT_PAD_LOG && s.ppu.frame < MT_PAD_LOG + 2) printf("frame %u line %d cyc %llu pc %04x read %04x -> %d (strobe %d)\n", s.ppu.frame, s.ppu.scanline, (unsigned long long)s.cpu.cyc, s.cpu.pc, addr, bit, p.strobe);
#endif
            p.shift[i] = (u8)(p.shift[i] << 1 | 1);
            v = (s.cpu.open_bus & 0xE0) | bit;
        } else {
            v = s.cpu.open_bus;
        }
    } else if (addr >= 0x6000) {
        if (!mapper_read_6000(n, addr, v)) v = read_page(n, (addr >> 13) - 3, addr);
    } else {
        v = mapper_read_low(n, addr);
    }
    s.cpu.open_bus = v;
    return v;
}

MT u8 bus_read(Nes& n, Cpu& c, u16 addr) {
    State& s = *n.s;
    if (addr < 0x2000) {
        u8 v = s.ram[addr & 0x7FF];
        c.open_bus = v;
        return v;
    }
    if (addr >= 0x8000) {
        int i = (addr >> 13) - 3;
        if (s.prg_kind[i] == PAGE_ROM) {
            u8 v = n.prg[s.prg_off[i] + (addr & 0x1FFF)];
            c.open_bus = v;
            // Maxi 15 switches banks with the value that it reads there.
            if (addr >= 0xFF80 && n.c->mapper == 234) {
                s.cpu = c;
                mapper_write(n, addr, v);
                c = s.cpu;
            }
            return v;
        }
    }
    s.cpu = c;
    u8 v = bus_read_io(n, addr);
    c = s.cpu;
    return v;
}

MT_COLD void bus_write_io(Nes& n, u16 addr, u8 v) {
#ifdef MT_STATS
    g_io_w++;
#endif
    State& s = *n.s;
    if (addr < 0x4000) {
        ppu_write_reg(n, addr & 7, v);
    } else if (addr < 0x4020) {
        if (addr == 0x4014) {
            s.cpu.oam_dma = 1;
            s.cpu.oam_dma_page = v;
            s.cpu.need_halt = 1;
        } else if (addr == 0x4016) {
            Pads& p = s.pads;
#ifdef MT_PAD_LOG
            if (s.ppu.frame >= MT_PAD_LOG && s.ppu.frame < MT_PAD_LOG + 2) printf("frame %u line %d cyc %llu pc %04x write 4016 = %02x  (pad now %02x)\n", s.ppu.frame, s.ppu.scanline, (unsigned long long)s.cpu.cyc, s.cpu.pc, v, pad_now(n, 0));
#endif
            u8 was = p.strobe;
            p.strobe = v & 1;
            if (was && !p.strobe) {
                p.shift[0] = pad_now(n, 0);
                p.shift[1] = pad_now(n, 1);
            }
        } else {
            apu_write(n, addr, v);
        }
    } else {
        if (addr >= 0x6000) {
            int i = (addr >> 13) - 3;
            if (s.prg_kind[i] == PAGE_RAM) n.prg_ram[s.prg_off[i] + (addr & 0x1FFF)] = v;
        }
        mapper_write(n, addr, v);
    }
}

MT void bus_write(Nes& n, Cpu& c, u16 addr, u8 v) {
    State& s = *n.s;
    c.open_bus = v;
    if (addr < 0x2000) {
        s.ram[addr & 0x7FF] = v;
    } else {
        s.cpu = c;
        bus_write_io(n, addr, v);
        c = s.cpu;
    }
}

// Read without side effects (tools, vectors, RAM watches).
MT u8 bus_peek(Nes& n, u16 addr) {
    State& s = *n.s;
    if (addr < 0x2000) return s.ram[addr & 0x7FF];
    if (addr >= 0x6000) {
        int i = (addr >> 13) - 3;
        u32 o = s.prg_off[i] + (addr & 0x1FFF);
        if (s.prg_kind[i] == PAGE_ROM) return n.prg[o];
        if (s.prg_kind[i] == PAGE_RAM || s.prg_kind[i] == PAGE_RAM_RO) return n.prg_ram[o];
    }
    return 0;
}

// ------------------------------------------------------------------- DMA

// OAM DMA and DMC fetches steal cycles before a CPU read. Runs on the State's CPU.
MT_COLD void process_dma(Nes& n, u16 read_addr) {
    Cpu& c = n.s->cpu;
#ifdef MT_DMA_LOG
    u64 log_start = c.cyc + 1; u16 log_da = n.s->apu.dmc_addr;
    bool log_dmc = c.dmc_dma, log_oam = c.oam_dma;
#endif
    bool skip_dummy = read_addr == 0x4016 || read_addr == 0x4017;
    bool internal = (read_addr & 0xFFE0) == 0x4000;
    // Halt cycle: the CPU repeats the read it was about to make. When the DMC
    // fetch address mirrors the controller port being read, /OE stays active
    // throughout and the controller sees a single read (as Mesen models it).
    bool hide = skip_dummy && c.dmc_dma && ((n.s->apu.dmc_addr ^ read_addr) & 0x1F) == 0;
    c.cyc++;
    if (!hide) bus_read(n, c, read_addr);
    end_cycle(n, c);
    c.need_halt = 0;

    u32 count = 0;
    u8 oam_addr = 0, value = 0;
    while (c.dmc_dma || c.oam_dma) {
        // The cycle about to run is a "get" cycle when its number is even.
        bool get = ((c.cyc + 1) & 1) == 0;
        bool dmc_ready = c.dmc_dma && !c.need_halt && !c.need_dummy_read;
        if (c.need_halt) c.need_halt = 0;
        else if (c.need_dummy_read) c.need_dummy_read = 0;
        c.cyc++;
        if (get) {
            if (dmc_ready) {
                u16 da = n.s->apu.dmc_addr;
                value = bus_read(n, c, da);
                // 2A03 glitch: while the CPU is halted on a $4000-$401F read
                // the internal registers still decode the low five address
                // bits, so the fetch also reads $4015/$4016/$4017. Reading
                // the port the CPU is already holding does not clock it again.
                if (internal) {
                    u16 ia = (u16)(0x4000 | (da & 0x1F));
                    if (ia == 0x4015 || ((ia == 0x4016 || ia == 0x4017) && ia != read_addr)) bus_read(n, c, ia);
                }
                end_cycle(n, c);
                dmc_fill(n, value);
                c.dmc_dma = 0;
            } else if (c.oam_dma) {
                value = bus_read(n, c, (u16)(c.oam_dma_page << 8 | oam_addr));
                end_cycle(n, c);
                oam_addr++;
                count++;
            } else {
                if (!skip_dummy) bus_read(n, c, read_addr);
                end_cycle(n, c);
            }
        } else if (c.oam_dma && (count & 1)) {
            bus_write(n, c, 0x2004, value);
            end_cycle(n, c);
            count++;
            if (count == 0x200) c.oam_dma = 0;
        } else {
            if (!skip_dummy) bus_read(n, c, read_addr);
            end_cycle(n, c);
        }
    }
#ifdef MT_DMA_LOG
    if (n.s->ppu.frame >= MT_DMA_LOG && n.s->ppu.frame < MT_DMA_LOG + 8 && (log_dmc || read_addr != 0x4014)) printf("DMA frame %u dmcaddr %04x halt@%llu addr %04x cycles %llu dmc %d oam %d\n", n.s->ppu.frame, log_da, (unsigned long long)log_start, read_addr, (unsigned long long)(c.cyc + 1 - log_start), log_dmc, log_oam);
#endif
}

MT u8 rd(Nes& n, Cpu& c, u16 addr) {
    if (c.need_halt) {
        n.s->cpu = c;
        process_dma(n, addr);
        c = n.s->cpu;
    }
    c.cyc++;
    u8 v = bus_read(n, c, addr);
    end_cycle(n, c);
    return v;
}

MT void wr(Nes& n, Cpu& c, u16 addr, u8 v) {
    c.cyc++;
    bus_write(n, c, addr, v);
    end_cycle(n, c);
}

// ------------------------------------------------------------------- CPU

MT void dummy(Nes& n, Cpu& c) { rd(n, c, c.pc); }
MT void push(Nes& n, Cpu& c, u8 v) { wr(n, c, 0x100 | c.sp--, v); }
MT u8 pop(Nes& n, Cpu& c) { return rd(n, c, 0x100 | ++c.sp); }
MT void nz(Cpu& c, u8 v) { c.p = (c.p & ~(FN | FZ)) | (v & FN) | (v == 0 ? FZ : 0); }

MT void op_adc(Cpu& c, u8 v) {
    u32 sum = c.a + v + (c.p & FC);
    u8 r = (u8)sum;
    c.p = (c.p & ~(FC | FV | FN | FZ)) | (sum > 0xFF ? FC : 0) | ((~(c.a ^ v) & (c.a ^ r) & 0x80) ? FV : 0) |
          (r & FN) | (r == 0 ? FZ : 0);
    c.a = r;
}
MT void op_cmp(Cpu& c, u8 reg, u8 v) {
    u8 r = reg - v;
    c.p = (c.p & ~(FC | FN | FZ)) | (reg >= v ? FC : 0) | (r & FN) | (r == 0 ? FZ : 0);
}
MT u8 op_asl(Cpu& c, u8 v) { u8 r = v << 1; c.p = (c.p & ~FC) | (v >> 7); nz(c, r); return r; }
MT u8 op_lsr(Cpu& c, u8 v) { u8 r = v >> 1; c.p = (c.p & ~FC) | (v & 1); nz(c, r); return r; }
MT u8 op_rol(Cpu& c, u8 v) { u8 r = v << 1 | (c.p & FC); c.p = (c.p & ~FC) | (v >> 7); nz(c, r); return r; }
MT u8 op_ror(Cpu& c, u8 v) { u8 r = v >> 1 | (c.p & FC) << 7; c.p = (c.p & ~FC) | (v & 1); nz(c, r); return r; }
MT u8 op_inc(Cpu& c, u8 v) { u8 r = v + 1; nz(c, r); return r; }
MT u8 op_dec(Cpu& c, u8 v) { u8 r = v - 1; nz(c, r); return r; }
MT u8 op_slo(Cpu& c, u8 v) { u8 r = op_asl(c, v); c.a |= r; nz(c, c.a); return r; }
MT u8 op_rla(Cpu& c, u8 v) { u8 r = op_rol(c, v); c.a &= r; nz(c, c.a); return r; }
MT u8 op_sre(Cpu& c, u8 v) { u8 r = op_lsr(c, v); c.a ^= r; nz(c, c.a); return r; }
MT u8 op_rra(Cpu& c, u8 v) { u8 r = op_ror(c, v); op_adc(c, r); return r; }
MT u8 op_dcp(Cpu& c, u8 v) { u8 r = v - 1; op_cmp(c, c.a, r); return r; }
MT u8 op_isb(Cpu& c, u8 v) { u8 r = v + 1; op_adc(c, (u8)~r); return r; }

// Interrupt entry (IRQ or NMI). Runs on the State's CPU.
MT_COLD void interrupt(Nes& n) {
    Cpu& c = n.s->cpu;
    dummy(n, c);
    dummy(n, c);
    push(n, c, c.pc >> 8);
    push(n, c, (u8)c.pc);
    u16 vec = 0xFFFE;
    if (c.need_nmi) {
        c.need_nmi = 0;
        vec = 0xFFFA;
    }
    push(n, c, (c.p | FR) & ~FB);
    c.p |= FI;
    u16 lo = rd(n, c, vec);
    u16 hi = rd(n, c, vec + 1);
    c.pc = lo | hi << 8;
}

#include "optab.inc"

// Execute one instruction (and take a pending interrupt after it).
//
// Decoding is staged rather than one case per opcode: every instruction runs
// the same short sequence of optional bus cycles (operand bytes, pointer
// bytes, the indexing fix-up read, the operand itself), then a small
// operation, then an optional write. Opcodes share those few bus-access
// sites, so GPU threads running different instructions stay in step.
MT void step(Nes& n, Cpu& c) {
    static const u8 mode_tab[256] = OPTAB_MODE;
    static const u8 op_tab[256] = OPTAB_OP;
    if (c.jammed) {
        dummy(n, c);
        return;
    }
    u8 opcode = rd(n, c, c.pc++);
    u8 mc = mode_tab[opcode];
    u8 m = mc & 15, cls = mc >> 4;

    // Cycle 2: every instruction reads the byte after the opcode.
    u8 t1 = rd(n, c, c.pc);
    if (m >= M_IMM) c.pc++;
    u16 addr = t1;
    u8 v = t1, r = 0;

    if (m >= M_ZPX) {
        bool is_abs = m >= M_ABS && m <= M_ABYW;
        bool wr_fix = m == M_ABXW || m == M_ABYW || m == M_IZYW;
        u8 idx = (m == M_ZPX || m == M_ABX || m == M_ABXW || m == M_IZX) ? c.x : c.y;
        // Cycle 3: second operand byte, or a read at the zero-page address.
        u16 a2 = is_abs ? c.pc : (u16)t1;
        if (is_abs) c.pc++;
        u8 t2 = rd(n, c, a2);
        bool need3 = false;
        u16 a3 = 0, base = 0;
        if (m <= M_ZPY) {
            addr = (u8)(t1 + idx);
        } else if (is_abs) {
            base = t1 | t2 << 8;
            addr = m == M_ABS ? base : (u16)(base + idx);
            // Indexing reads the un-carried address: always for writes, on a page cross for reads.
            need3 = m != M_ABS && (((base ^ addr) & 0xFF00) || wr_fix);
            a3 = (base & 0xFF00) | (addr & 0xFF);
        } else if (m == M_IZX) {
            need3 = true;
            a3 = (u8)(t1 + c.x);
        } else {
            need3 = true;
            a3 = (u8)(t1 + 1);
        }
        if (need3) {
            // Cycle 4: pointer byte, or the indexing fix-up read.
            u8 t3 = rd(n, c, a3);
            bool need4 = false;
            u16 a4 = 0;
            if (m == M_IZX) {
                need4 = true;
                a4 = (u8)(t1 + c.x + 1);
            } else if (m >= M_IZY) {
                base = t2 | t3 << 8;
                addr = base + c.y;
                need4 = ((base ^ addr) & 0xFF00) || wr_fix;
                a4 = (base & 0xFF00) | (addr & 0xFF);
            }
            if (need4) {
                // Cycle 5: pointer high byte, or the fix-up read.
                u8 t4 = rd(n, c, a4);
                if (m == M_IZX) addr = t3 | t4 << 8;
            }
        }
    }

    if (m >= M_ZP && (cls == 1 || cls == 3)) v = rd(n, c, addr);
    else if (cls == 4) v = c.a;
    if (cls == 3) wr(n, c, addr, v);

    u8 o = op_tab[opcode];
    switch (o) {
        case O_ORA: c.a |= v; nz(c, c.a); break;
        case O_AND: c.a &= v; nz(c, c.a); break;
        case O_EOR: c.a ^= v; nz(c, c.a); break;
        case O_ADC: op_adc(c, v); break;
        case O_SBC: op_adc(c, (u8)~v); break;
        case O_CMP: op_cmp(c, c.a, v); break;
        case O_CPX: op_cmp(c, c.x, v); break;
        case O_CPY: op_cmp(c, c.y, v); break;
        case O_BIT: c.p = (c.p & ~(FN | FV | FZ)) | (v & (FN | FV)) | ((c.a & v) == 0 ? FZ : 0); break;
        case O_LDA: c.a = v; nz(c, v); break;
        case O_LDX: c.x = v; nz(c, v); break;
        case O_LDY: c.y = v; nz(c, v); break;
        case O_LAX: c.a = v; c.x = v; nz(c, v); break;
        case O_NOP: case O_NOPI: break;
        case O_ANC: c.a &= v; nz(c, c.a); c.p = (c.p & ~FC) | (c.a >> 7); break;
        case O_ALR: c.a = op_lsr(c, c.a & v); break;
        case O_ARR: {
            u8 t = ((c.a & v) >> 1) | (c.p & FC) << 7;
            c.a = t;
            nz(c, t);
            c.p = (c.p & ~(FC | FV)) | ((t >> 6) & 1) | ((((t >> 6) ^ (t >> 5)) & 1) ? FV : 0);
        } break;
        case O_XAA: c.a = (c.a | 0xEE) & c.x & v; nz(c, c.a); break;
        case O_AXS: {
            u8 t = c.a & c.x;
            c.p = (c.p & ~FC) | (t >= v ? FC : 0);
            c.x = t - v;
            nz(c, c.x);
        } break;
        case O_LAS: r = v & c.sp; c.a = r; c.x = r; c.sp = r; nz(c, r); break;

        case O_STA: r = c.a; break;
        case O_STX: r = c.x; break;
        case O_STY: r = c.y; break;
        case O_SAX: r = c.a & c.x; break;
        // The unstable stores: the value is ANDed with (high byte of the base
        // address + 1), and on a page cross that also replaces the high byte.
        case O_SHY: case O_SHX: case O_SHA: case O_TAS: {
            u8 idx = o == O_SHY ? c.x : c.y;
            u8 reg = o == O_SHY ? c.y : o == O_SHX ? c.x : (c.a & c.x);
            if (o == O_TAS) c.sp = reg;
            u16 base = addr - idx;
            r = reg & (u8)((base >> 8) + 1);
            if ((base ^ addr) & 0xFF00) addr = (addr & 0xFF) | (r << 8);
        } break;

        case O_ASL: r = op_asl(c, v); break;
        case O_LSR: r = op_lsr(c, v); break;
        case O_ROL: r = op_rol(c, v); break;
        case O_ROR: r = op_ror(c, v); break;
        case O_INC: r = op_inc(c, v); break;
        case O_DEC: r = op_dec(c, v); break;
        case O_SLO: r = op_slo(c, v); break;
        case O_RLA: r = op_rla(c, v); break;
        case O_SRE: r = op_sre(c, v); break;
        case O_RRA: r = op_rra(c, v); break;
        case O_DCP: r = op_dcp(c, v); break;
        case O_ISB: r = op_isb(c, v); break;

        case O_INX: c.x++; nz(c, c.x); break;
        case O_INY: c.y++; nz(c, c.y); break;
        case O_DEX: c.x--; nz(c, c.x); break;
        case O_DEY: c.y--; nz(c, c.y); break;
        case O_TAX: c.x = c.a; nz(c, c.x); break;
        case O_TAY: c.y = c.a; nz(c, c.y); break;
        case O_TXA: c.a = c.x; nz(c, c.a); break;
        case O_TYA: c.a = c.y; nz(c, c.a); break;
        case O_TSX: c.x = c.sp; nz(c, c.x); break;
        case O_TXS: c.sp = c.x; break;
        case O_CLC: c.p &= ~FC; break;
        case O_SEC: c.p |= FC; break;
        case O_CLI: c.p &= ~FI; break;
        case O_SEI: c.p |= FI; break;
        case O_CLV: c.p &= ~FV; break;
        case O_CLD: c.p &= ~FD; break;
        case O_SED: c.p |= FD; break;
        case O_PHA: push(n, c, c.a); break;
        case O_PHP: push(n, c, c.p | FB | FR); break;
        case O_PLA: dummy(n, c); c.a = pop(n, c); nz(c, c.a); break;
        case O_PLP: dummy(n, c); c.p = pop(n, c) & ~(FB | FR); break;
        case O_RTS: {
            u16 lo = pop(n, c);
            u16 hi = pop(n, c);
            dummy(n, c);
            dummy(n, c);
            c.pc = (lo | hi << 8) + 1;
        } break;
        case O_RTI: {
            dummy(n, c);
            c.p = pop(n, c) & ~(FB | FR);
            u16 lo = pop(n, c);
            u16 hi = pop(n, c);
            c.pc = lo | hi << 8;
        } break;
        case O_BRK: {
            u16 pc = c.pc + 1;
            push(n, c, pc >> 8);
            push(n, c, (u8)pc);
            u16 vec = 0xFFFE;
            if (c.need_nmi) {
                c.need_nmi = 0;
                vec = 0xFFFA;
            }
            push(n, c, c.p | FB | FR);
            c.p |= FI;
            u16 lo = rd(n, c, vec);
            u16 hi = rd(n, c, vec + 1);
            c.pc = lo | hi << 8;
            // The handler's first instruction runs before any NMI.
            c.prev_need_nmi = 0;
        } break;
        case O_JMP: c.pc = addr; break;
        case O_JMPI: {
            u16 lo = rd(n, c, addr);
            u16 hi = rd(n, c, (addr & 0xFF00) | ((addr + 1) & 0xFF));
            c.pc = lo | hi << 8;
        } break;
        case O_JSR: {
            dummy(n, c);
            u16 pc = c.pc - 1;
            push(n, c, pc >> 8);
            push(n, c, (u8)pc);
            c.pc = addr;
        } break;
        case O_BR: {
            // Opcode bits 7-6 pick the flag, bit 5 the wanted value.
            static const u8 flag[4] = {FN, FV, FC, FZ};
            bool take = ((c.p & flag[opcode >> 6]) != 0) == (((opcode >> 5) & 1) != 0);
            if (take) {
                // A taken branch that stays in its page delays an interrupt
                // that arrived on its last cycle.
                if (c.run_irq && !c.prev_run_irq) c.run_irq = 0;
                dummy(n, c);
                u16 t = c.pc + (int8_t)v;
                if ((c.pc ^ t) & 0xFF00) dummy(n, c);
                c.pc = t;
            }
        } break;
        default:  // KIL: the CPU locks up until reset
            c.pc--;
            c.jammed = 1;
            return;
    }

    if (cls == 2 || cls == 3) wr(n, c, addr, r);
    else if (cls == 4) c.a = r;

    if (c.prev_run_irq | c.prev_need_nmi) {
        n.s->cpu = c;
        interrupt(n);
        c = n.s->cpu;
    }
}

// --------------------------------------------------------- power, frames

MT_COLD void start_cpu(Nes& n) {
    Cpu& c = n.s->cpu;
    c.pc = bus_peek(n, 0xFFFC) | bus_peek(n, 0xFFFD) << 8;
    c.next_event = 0;
    resched(n);
    for (int i = 0; i < 8; i++) {
        c.cyc++;
        end_cycle(n, c);
    }
}

MT_COLD void ppu_power(Nes& n);
MT_COLD void ppu_reset(Nes& n);

// Power-on. The caller has zeroed the State and both RAMs.
MT_COLD void nes_power(Nes& n) {
    Cpu& c = n.s->cpu;
    c.sp = 0xFD;
    c.p = FI;
    ppu_power(n);
    apu_reset(n, false);
    mapper_init(n);
    ppu_schedule(n);
    start_cpu(n);
}

// The Reset button.
MT_COLD void nes_reset(Nes& n) {
    Cpu& c = n.s->cpu;
    c.sp -= 3;
    c.p |= FI;
    c.irq_line = 0;
    c.nmi_line = c.prev_nmi_line = c.need_nmi = c.prev_need_nmi = 0;
    c.run_irq = c.prev_run_irq = 0;
    c.need_halt = c.need_dummy_read = c.dmc_dma = c.oam_dma = 0;
    c.jammed = 0;
    ppu_reset(n);
    apu_reset(n, true);
    ppu_schedule(n);
    start_cpu(n);
}

// One frame: hold the given buttons and run until the PPU finishes the
// visible picture (start of scanline 240). `pads` = pad1 | pad2 << 8,
// bit 16 = press Reset first.
MT void nes_frame(Nes& n, u32 pads) {
    State& s = *n.s;
    if (pads & 0x10000) nes_reset(n);
    s.pads.buttons[0] = (u8)pads;
    s.pads.buttons[1] = (u8)(pads >> 8);
    s.pads.polled = 0;
    s.cpu.frame_done = 0;
    Cpu c = s.cpu;
    while (!c.frame_done) step(n, c);
    s.cpu = c;
}

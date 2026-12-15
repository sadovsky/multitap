#!/usr/bin/env python3
"""Build small synthetic NROM test ROMs that measure, for every frame, exactly
where the NMI interrupted a counting loop (to 2 CPU cycles), and compare the
measurements between multitap and a reference core.

    tools/timing_rom.py [--dma] [--pad] [--dmc] [--rate R] [--len L] [--align N] [--loop] ...

Every frame the NMI handler stores two bytes at $0200+: the low byte of the
interrupted PC and the loop counter. Any difference in stolen cycles (DMC
fetches, sprite DMA), interrupt timing or frame length shows up in them.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "python"))


class Asm:
    def __init__(self, org):
        self.org = org
        self.b = bytearray()
        self.labels = {}
        self.fix = []

    def pc(self):
        return self.org + len(self.b)

    def label(self, name):
        self.labels[name] = self.pc()

    def db(self, *v):
        self.b += bytes(v)

    def absolute(self, op, target):
        self.db(op)
        if isinstance(target, str):
            self.fix.append((len(self.b), target, "abs"))
            self.db(0, 0)
        else:
            self.db(target & 0xFF, target >> 8)

    def branch(self, op, target):
        self.db(op)
        self.fix.append((len(self.b), target, "rel"))
        self.db(0)

    def done(self):
        for pos, name, kind in self.fix:
            t = self.labels[name]
            if kind == "abs":
                self.b[pos] = t & 0xFF
                self.b[pos + 1] = t >> 8
            else:
                d = t - (self.org + pos + 1)
                assert -128 <= d < 128, name
                self.b[pos] = d & 0xFF
        return bytes(self.b)


def build(dma=False, pad=False, dmc=False, rate=15, length=0x20, align=0, loop=False, start=10, mask=0, irq=False, restart=0, padtable=False, nobranch=False, nops=12):
    a = Asm(0xC000)
    a.label("reset")
    a.db(0x78, 0xD8, 0xA2, 0xFF, 0x9A)            # sei cld ldx #$ff txs
    a.db(0xA9, 0x40)
    a.absolute(0x8D, 0x4017)                      # frame IRQ off
    for i in range(2):                            # wait two vblanks
        a.label("vb%d" % i)
        a.absolute(0x2C, 0x2002)
        a.branch(0x10, "vb%d" % i)
    a.db(0xA9, 0x00, 0x85, 0x10, 0xA9, 0x02, 0x85, 0x11)   # pointer $10 = $0200
    a.db(0xA9, 0x00, 0x85, 0x00, 0x85, 0x01)               # counter, frame number
    a.db(0xA9, (0x80 if irq else 0) | (0x40 if loop else 0) | rate)
    a.absolute(0x8D, 0x4010)
    a.db(0xA9, 0x00)
    a.absolute(0x8D, 0x4012)
    a.db(0xA9, length)
    a.absolute(0x8D, 0x4013)
    a.db(0xA9, mask)
    a.absolute(0x8D, 0x2001)
    a.db(0xA9, 0x80)
    a.absolute(0x8D, 0x2000)                      # NMI on
    if irq:
        a.db(0x58)                                # cli
    a.label("main")
    for _ in range(nops):
        a.db(0xEA)                                # nop x12: the PC tells where we were
    a.db(0xE6, 0x00)                              # inc $00
    a.absolute(0x4C, "main")

    a.label("irq")
    a.db(0xE6, 0x02)                              # inc $02
    a.db(0xA9, 0x0F)
    a.absolute(0x8D, 0x4015)                      # acknowledge, stop
    a.db(0x40)

    a.label("nmi")
    a.db(0xA5, 0x11, 0xC9, 0x08)                  # lda $11 ; cmp #8
    a.branch(0xB0, "skip")                        # bcs: table full
    a.db(0xBA)                                    # tsx
    a.db(0xBD, 0x02, 0x01)                        # lda $0102,x  (interrupted PC low)
    a.db(0xA0, 0x00, 0x91, 0x10)                  # ldy #0 ; sta ($10),y
    a.db(0xA5, 0x03 if padtable else 0x00, 0xC8, 0x91, 0x10)   # lda $00 (or last pad value) ; iny ; sta ($10),y
    a.db(0xA9, 0x00, 0x85, 0x00)                  # lda #0 ; sta $00
    a.db(0x18, 0xA5, 0x10, 0x69, 0x02, 0x85, 0x10)  # clc ; lda $10 ; adc #2 ; sta $10
    a.branch(0x90, "nc")
    a.db(0xE6, 0x11)                              # inc $11
    a.label("nc")
    a.label("skip")
    if dma:
        a.db(0xA9, 0x07)
        a.absolute(0x8D, 0x4014)
    if pad:
        a.db(0xA9, 0x01)
        a.absolute(0x8D, 0x4016)
        a.db(0xA9, 0x00)
        a.absolute(0x8D, 0x4016)
        a.db(0xA2, 0x08)
        a.label("rdpad")
        a.absolute(0xAD, 0x4016)
        a.db(0x4A, 0x26, 0x03, 0xCA)              # lsr ; rol $03 ; dex
        a.branch(0xD0, "rdpad")
        a.db(0xA5, 0x03, 0x18, 0x65, 0x04, 0x85, 0x04)   # $04 += pad value (shows deleted bits)
        if not nobranch:
            a.db(0xA5, 0x03, 0xC9, 0x5A)                 # cmp #$5A (the value both runs hold)
            a.branch(0xF0, "padok")
            a.db(0xE6, 0x05)                             # $05 = number of corrupted reads
            a.label("padok")
    a.db(0xE6, 0x01)                              # inc $01
    if dmc:
        a.db(0xA5, 0x01)
        if restart:
            a.db(0x29, restart)                   # and #mask: start again every few frames
            a.db(0xC9, start & restart)
        else:
            a.db(0xC9, start)
        a.branch(0xD0, "nodmc")
        for _ in range(align):
            a.db(0xEA)
        a.db(0xA9, 0x0F)
        a.absolute(0x8D, 0x4015)
        a.db(0xA9, 0x1F)
        a.absolute(0x8D, 0x4015)
        a.label("nodmc")
    a.db(0x40)                                    # rti
    code = a.done()
    prg = bytearray(0x4000)
    for i in range(len(prg)):
        prg[i] = (i * 7 + (i >> 8) * 13) & 0xFF   # sample data
    prg[:len(code)] = code
    for off, name in ((0x3FFA, "nmi"), (0x3FFC, "reset"), (0x3FFE, "irq")):
        prg[off] = a.labels[name] & 0xFF
        prg[off + 1] = a.labels[name] >> 8
    header = bytes([0x4E, 0x45, 0x53, 0x1A, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0])
    return header + bytes(prg)


def run(rom_path, frames=820, core="mesen"):
    import numpy as np
    from refcore import RefCore
    import multitap as mt
    ref = RefCore(rom_path, core)
    nes = mt.Batch(rom_path, 1, mt.CPU)
    for f in range(frames):
        ref.step(0x5A)
    nes.step(np.full((1, frames), 0x5A, dtype=np.uint32))
    a = np.frombuffer(ref.ram, dtype=np.uint8)[:0x800].copy()
    b = nes.ram()[0]
    return a, b


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dma", action="store_true")
    ap.add_argument("--pad", action="store_true")
    ap.add_argument("--dmc", action="store_true")
    ap.add_argument("--loop", action="store_true")
    ap.add_argument("--irq", action="store_true")
    ap.add_argument("--rate", type=int, default=15)
    ap.add_argument("--len", type=int, default=0x20)
    ap.add_argument("--align", type=int, default=0)
    ap.add_argument("--start", type=int, default=10)
    ap.add_argument("--restart", type=int, default=0)
    ap.add_argument("--mask", type=lambda x: int(x, 0), default=0)
    ap.add_argument("--padtable", action="store_true")
    ap.add_argument("--nops", type=int, default=12, help="NOPs in the counting loop before inc/jmp")
    ap.add_argument("--core", default="mesen")
    ap.add_argument("--out", default=os.path.join(__import__("tempfile").gettempdir(), "multitap-timing.nes"))
    ap.add_argument("-v", action="store_true")
    a = ap.parse_args()
    open(a.out, "wb").write(build(a.dma, a.pad, a.dmc, a.rate, a.len, a.align, a.loop, a.start, a.mask, a.irq, a.restart, a.padtable, nops=a.nops))
    ref, mine = run(a.out, core=a.core)
    n = 0
    first = None
    for f in range(768):
        r = tuple(ref[0x200 + 2 * f:0x202 + 2 * f])
        m = tuple(mine[0x200 + 2 * f:0x202 + 2 * f])
        if r != m:
            n += 1
            if first is None:
                first = f
            if a.v and n <= 12:
                print("  frame %d: ref pc=%02X count=%d   mt pc=%02X count=%d" % (f, r[0], r[1], m[0], m[1]))
    print("differing frames: %d of 768%s; irq count ref=%d mt=%d; pad sum ref=%02X mt=%02X, bad reads ref=%d mt=%d" % (n, "" if first is None else " (first %d)" % first, ref[2], mine[2], ref[4], mine[4], ref[5], mine[5]))

#!/usr/bin/env python3
"""Compare multitap with a reference libretro core, frame by frame.

    tools/compare.py ROM [--frames N] [--core mesen|fceumm|nestopia|quicknes] [--seed S] [--gpu]

Both run the same pseudo-random input from power-on; the 2K RAM is compared
after every frame. Prints the first frame where it differs, or says the RAM
was identical throughout. Exit code 0 = identical, 1 = differs, 2 = error.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "python"))
import numpy as np


def make_pads(frames, seed):
    """Random input held for a few frames at a time, never left+right or up+down
    (reference cores filter those), with early Start presses to get past title screens."""
    rng = np.random.RandomState(seed)
    pads = np.zeros(frames, dtype=np.uint32)
    f = 0
    while f < frames:
        hold = int(rng.randint(1, 20))
        p = int(rng.randint(256))
        if rng.randint(4) == 0:
            p = 0
        if rng.randint(6) == 0:
            p |= 0x10
        if p & 0x03 == 0x03:
            p &= ~0x02
        if p & 0x0C == 0x0C:
            p &= ~0x04
        pads[f:f + hold] = p
        f += hold
    return pads


def compare(rom, frames=3000, core="mesen", seed=1, backend=None):
    from refcore import RefCore
    import multitap as mt
    ref = RefCore(rom, core)
    nes = mt.Batch(rom, 1, mt.CPU if backend is None else backend)
    pads = make_pads(frames, seed)
    ref_ram = np.frombuffer(ref.ram, dtype=np.uint8)
    chunk = 1
    for f in range(frames):
        p = int(pads[f])
        ref.step(p)
        nes.step(p)
        b = nes.ram()[0]
        a = ref_ram[:0x800]
        if not np.array_equal(a, b):
            d = np.nonzero(a != b)[0]
            return f, [(int(x), int(a[x]), int(b[x])) for x in d[:8]], len(d)
    return None, [], 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("rom")
    ap.add_argument("--frames", type=int, default=3000)
    ap.add_argument("--core", default="mesen")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--gpu", action="store_true")
    a = ap.parse_args()
    try:
        f, diffs, n = compare(a.rom, a.frames, a.core, a.seed, 1 if a.gpu else 0)
    except Exception as e:
        print("ERROR %s" % e)
        sys.exit(2)
    if f is None:
        print("SAME %d frames" % a.frames)
        sys.exit(0)
    print("DIFF frame %d (%d bytes): %s" % (f, n, " ".join("$%03X ref=%02X mt=%02X" % d for d in diffs)))
    sys.exit(1)

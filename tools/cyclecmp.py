#!/usr/bin/env python3
"""Compare CPU cycles per frame and the PC at each frame boundary between
multitap and the Mesen libretro core (read from Mesen's save state).

    tools/cyclecmp.py ROM [--frames N] [--seed S | --pads movie.bin] [--show K]
"""
import argparse
import os
import re
import struct
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import compare
from refcore import RefCore


def ref_cpu(blob):
    # "MST", version info (11 bytes), 40 hex chars of SHA-1, name, then the CPU block.
    n = struct.unpack_from("<I", blob, 54)[0]
    base = 58 + n + 4
    pc = struct.unpack_from("<H", blob, base + 8)[0]
    cyc = struct.unpack_from("<Q", blob, base + 15)[0]
    return cyc, pc, blob[base:base + 32]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("rom")
    ap.add_argument("--frames", type=int, default=2400)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--show", type=int, default=6)
    ap.add_argument("--pads", help="movie (u32 per frame) to play instead of scripted input")
    a = ap.parse_args()
    if a.pads:
        import numpy as np
        pads = np.fromfile(a.pads, dtype="<u4")[:a.frames]
        a.frames = len(pads)
    else:
        pads = compare.make_pads(a.frames, a.seed)
    with tempfile.NamedTemporaryFile(suffix=".bin", delete=False) as f:
        pads.astype("<u4").tofile(f)
        padfile = f.name
    out = subprocess.run([os.environ.get("MT_BIN") or os.path.join(HERE, "..", "build", "mt"), "run", a.rom, str(a.frames), "--pads", padfile, "--trace", "0", str(a.frames)],
                         capture_output=True, text=True).stdout
    os.unlink(padfile)
    mine = {}
    for l in out.splitlines():
        m = re.match(r"frame (\d+) pad \w+ cycles (\d+) pc (\w+)", l)
        if m:
            mine[int(m.group(1))] = (int(m.group(2)), int(m.group(3), 16), l)
    ref = RefCore(a.rom)
    last = None
    shown = 0
    for f in range(a.frames):
        ref.step(int(pads[f]))
        cyc, pc, raw = ref_cpu(ref.serialize())
        if last is not None and f in mine:
            d = cyc - last
            if d != mine[f][0] or pc != mine[f][1]:
                print("frame %d: ref cycles %d pc %04X | mt cycles %d pc %04X" % (f, d, pc, mine[f][0], mine[f][1]))
                print("    " + mine[f][2][:150])
                shown += 1
                if shown >= a.show:
                    break
        last = cyc
    if not shown:
        print("no cycle/PC differences in %d frames" % a.frames)

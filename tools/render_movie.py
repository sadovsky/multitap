#!/usr/bin/env python3
"""Render a movie (raw u32 pads per frame, from power-on) to an MP4 with the
held buttons drawn under the picture.

    tools/render_movie.py ROM movie.bin out.mp4 [--scale 2] [--from F] [--to F]
"""
import argparse
import os
import subprocess
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "python"))
import multitap as mt

NAMES = ((0x02, "<"), (0x08, "^"), (0x04, "v"), (0x01, ">"), (0x20, "s"), (0x10, "S"), (0x40, "B"), (0x80, "A"))

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("rom")
    ap.add_argument("movie")
    ap.add_argument("out")
    ap.add_argument("--scale", type=int, default=2)
    ap.add_argument("--from", dest="start", type=int, default=0)
    ap.add_argument("--to", dest="end", type=int)
    a = ap.parse_args()
    pads = np.fromfile(a.movie, dtype="<u4")
    end = len(pads) if a.end is None else min(a.end, len(pads))
    core = mt.Core(a.rom, video=True)
    if a.start:
        core.want_video = False
        core.run(pads[:a.start])
        core.want_video = True
    h = 240 + 8
    ff = subprocess.Popen(["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "256x%d" % h,
                           "-r", "60.0988", "-i", "-", "-vf", "scale=iw*%d:ih*%d:flags=neighbor" % (a.scale, a.scale),
                           "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p", a.out], stdin=subprocess.PIPE)
    frame = np.zeros((h, 256, 3), dtype=np.uint8)
    for f in range(a.start, end):
        p = int(pads[f])
        core.step(p)
        frame[:240] = core.image()
        frame[240:] = 24
        for i, (bit, _) in enumerate(NAMES):   # one lit block per held button
            frame[242:246, 8 + i * 12:16 + i * 12] = (255, 220, 60) if p & bit else (70, 70, 70)
        ff.stdin.write(frame.tobytes())
    ff.stdin.close()
    ff.wait()
    print("wrote %s: %d frames" % (a.out, end - a.start))

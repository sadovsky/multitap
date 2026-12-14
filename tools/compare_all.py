#!/usr/bin/env python3
"""Run tools/compare.py over every ROM in a directory, several at a time.

    tools/compare_all.py [DIR] [--frames N] [--jobs J] [--out results.tsv] [--only SUBSTR]

Writes one line per ROM: status, mapper, first differing frame, name.
"""
import argparse
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))


def one(path, frames, core):
    try:
        r = subprocess.run([sys.executable, os.path.join(HERE, "compare.py"), path, "--frames", str(frames), "--core", core],
                           capture_output=True, text=True, timeout=1800)
        lines = r.stdout.strip().splitlines()
        return lines[-1] if lines else "ERROR no output (rc %d) %s" % (r.returncode, r.stderr.strip()[-200:])
    except subprocess.TimeoutExpired:
        return "ERROR timeout"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("dir", help="directory of .nes files")
    ap.add_argument("--frames", type=int, default=2400)
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--core", default="mesen")
    ap.add_argument("--out", default="out/compare.tsv")
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    roms = sorted(f for f in os.listdir(a.dir) if f.lower().endswith(".nes") and a.only.lower() in f.lower())
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    done = 0
    with open(a.out, "w") as out, ThreadPoolExecutor(a.jobs) as ex:
        for name, res in zip(roms, ex.map(lambda f: one(os.path.join(a.dir, f), a.frames, a.core), roms)):
            out.write("%s\t%s\n" % (res, name))
            out.flush()
            done += 1
    print("done", done)

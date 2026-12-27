# multitap

A batch NES emulator for tool-assisted speedrun (TAS) work: thousands of
consoles run at once on a GPU so a search can try many input sequences in
parallel.

One C++17 core (`src/`) is compiled twice: by `nvcc` into CUDA kernels (one
GPU thread per console) and by `g++` into an OpenMP CPU reference. Timing
follows Mesen; movies made here are checked by replaying them on the Mesen
libretro core.

## Performance

Frames emulated per second on one desktop (RTX 5070 12 GB, Core i9-9900K),
one 40 KB NROM game, every console given its own random input so the states
diverge as they do in a search. `build/mt bench ROM --gpu --n N`.

| | consoles at once | frames/s in total |
|---|---|---|
| Mesen (libretro core), one CPU thread | 1 | 239 |
| multitap CPU backend, one thread | 1 | 2,193 |
| multitap CPU backend, 16 threads | 1,024 | 19,761 |
| multitap GPU | 1,024 | 22,276 |
| multitap GPU | 8,192 | 157,204 |
| multitap GPU | 32,768 | 289,437 |
| multitap GPU | 65,536 | 365,003 |

At 65,536 consoles the GPU does the work of about 1,500 Mesen threads. Each
console then runs at only 5 to 6 frames per second, so this is for searching
many states at once, not for running one game fast. Over a longer run (1,800
frames) the 65,536 figure settles near 307,000 as the states spread out.

The machine was busy with other work during these runs (load average about
36, GPU shared), so treat them as a floor. multitap produced no picture or
sound in these runs and Mesen did, which is part of the single-thread gap.

## Build

    make            # CUDA + CPU backends (needs /usr/local/cuda/bin/nvcc)
    make CUDA=0     # CPU only

Both write `build/libmultitap.so` and the `build/mt` command line tool.

    build/mt run ROM FRAMES [--shot out.ppm] [--pads movie.bin] [--hash N]

## Python

`python/multitap.py` wraps the library: `Batch(rom, n, backend)` with
`power`, `step(pads)`, `peek(addrs)`, `hash`, `save`/`load`, `broadcast`
and `gather` (copy consoles over each other, the fork step of a search).

Pads are one u32 per frame: pad 1 in the low byte, pad 2 in the next, bit 16
is Reset. Buttons: A=80 B=40 Select=20 Start=10 Up=08 Down=04 Left=02
Right=01.

## TAS search (`python/tas.py`)

A beam search over controller input. Every generation each surviving state
is forked, each fork holds a button combination for a few frames, and the
next survivors are picked partly by a game score and partly for novelty
(rarely visited places). When every path dies or the score stops improving
the search goes back along its best path and tries again.

    # play until the game is finished
    python/tas.py GAME.py ROM --gens 0 --out out/run

    # continue from a movie
    python/tas.py GAME.py ROM --resume out/run.bin --gens 0 --out out/run2

    # make a finished movie faster: follow its route, search each stage
    # again one frame per decision, stop at the first arrival in the next
    python/tas.py GAME.py ROM --refine out/run.bin --hold 1 --out out/fast

    # polish a movie that is already tight: replace a stage (or --span N
    # stages at once) only when the whole movie then ends sooner
    python/tas.py GAME.py ROM --refine out/run.bin --polish --hold 1 --out out/polished

Each run writes `<out>.bin` (raw pads from power-on) and `<out>.fm2`
(FCEUX). Search and refine then replay the movie on Mesen and print MATCH
or DIFFERENT.

No game is included. `GAME.py` is a file of your own with a subclass of
`tas.Game` in it:

    from tas import Game, START, A, RIGHT
    import numpy as np

    class MyGame(Game):
        intro = [0] * 30 + [START] + [0] * 20   # pads from power-on to control
        actions = [RIGHT, RIGHT | A, 0]         # button combinations to try
        addrs = [0x0010, 0x0011, 0x0020]        # RAM the game is judged by

        def judge(self, v, aux):                # v: (n, len(addrs)) bytes
            v = v.astype(np.int64)
            score = v[:, 0] * 256 + v[:, 1]     # higher is better
            dead = v[:, 2] == 0                 # states to drop
            cell = v[:, 2]                      # situation, for diversity
            place = cell * 4096 + score // 16   # situation + position, for novelty
            return score, dead, cell, place

        def done(self, v):                      # one row: the game is finished
            return False

For `--refine`, also give `stage_of(v)` (an integer per row; the movie's
route is the sequence of stages it goes through) and `stage_name(st)`.

## Tools

- `tools/render_movie.py ROM movie.bin out.mp4`: video with the held buttons.
- `tools/compare.py`, `tools/compare_all.py`: RAM comparison against a
  libretro reference core over a ROM or a directory of ROMs.
- `tools/cyclecmp.py`: per-frame CPU cycle comparison against Mesen.
- `tools/timing_rom.py`: builds small test ROMs for interrupt, DMA and
  controller timing and compares the result with a reference core.
- `tools/run_tests.sh`: runs a directory of test ROMs.

The reference cores and ROMs are not part of this repository; the tools
take ROM paths as arguments, and look for `<name>_libretro.so` cores in
`$MULTITAP_CORES` or in a `cores` directory at the top of the repository.

## Accuracy

Compared with Mesen over 2,400 frames of scripted input on 857 USA ROM
dumps: 733 identical, 122 different, 2 unsupported (mappers 15 and 65).
(Measured with a local `src/fixes.inc` correcting about thirty bad headers.)
Some of the differences come from Mesen attaching peripherals by itself
(paddle, four-player adapter, light gun) rather than from emulation.

A later fix to MMC3-style interrupts (rendering switched on through $2001
in mid-frame) is not in those numbers. Old and new builds were run on 1,148
USA dumps for 3,600 frames: 21 behave differently. Against Mesen, 9 of the
21 became identical, 8 more stay identical for longer and 4 differ from the
same frame as before.

## License

MIT, see `LICENSE`. No ROMs or other game data are included.

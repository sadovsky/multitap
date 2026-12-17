#!/usr/bin/env python3
"""Beam search over options on the batch emulator.

An option is a closed-loop controller: a function of (frame within the
chunk, RAM bytes of each console) that returns each console's buttons. Every
generation each surviving line is forked into every option and all of them
run for `chunk` frames, one frame at a time, each console reading its own RAM.
The survivors are the best lines by score, at most `per` from each place
(a game-chosen grouping of RAM, e.g. positions), so lines that are setting
something up are not all crowded out by the leader.

The result is a plan (the option chosen for each chunk) as well as the pads.
Because options react to the game, a plan can be replayed on another emulator
core whose timing differs slightly and usually still does what it did here;
`replay` runs a plan on any object with step(pad) and a RAM view.

    game = Game(addrs=[...], options=[f0, f1, ...], judge=judge)
    res = search(batch, game, chunk=41, per=4)

judge(v) gets v, an (n, len(addrs)) int32 array, and returns
    score  float array, higher is better
    over   bool array, the line has ended (won or lost)
    won    bool array, the line has ended in the goal
    place  int64 array, the grouping key for diversity
"""
import os, time
import numpy as np


SUB = 10         # open-loop options: frames between checks for a finished line


class Game:
    def __init__(self, addrs, options, judge, lead=None, names=None, openloop=False):
        self.openloop = openloop                # options ignore the RAM: whole chunks go in few calls
        self.addrs = np.asarray(addrs, dtype=np.uint16)
        self.options = options
        self.judge = judge
        self.lead = lead or []                  # fixed pads played before the search (same for every line)
        self.names = names or [str(i) for i in range(len(options))]


def _pads_for(game, opt, i, v):
    pads = np.zeros(len(opt), dtype=np.uint32)
    for k, f in enumerate(game.options):
        m = opt == k
        if m.any():
            pads[m] = f(i, v[m])
    return pads


def search(b, game, chunk, per=4, limit=3000, log=print, keep=None):
    """Run the beam from console 0 of batch `b`. Returns a dict with plan,
    pads (from the start state, lead included), frames and the final RAM
    bytes, or None if no line reaches the goal within `limit` frames."""
    n, K = b.n, len(game.options)
    M = keep or n // K
    M = min(M, n // K)
    used = M * K
    b.broadcast(0)
    if game.lead:
        b.step(np.tile(np.asarray(game.lead, dtype=np.uint32), (n, 1)))
    surv = np.zeros(M, dtype=np.int64)          # console index of each survivor
    hist = []                                   # per generation: parent slot, option, pads (n, chunk)
    opt = np.tile(np.arange(K), M)
    opt = np.r_[opt, np.zeros(n - used, dtype=np.int64)]
    t0, frames = time.time(), len(game.lead)
    for g in range(limit // chunk + 1):
        src = np.r_[np.repeat(surv, K), np.zeros(n - used, dtype=np.int64)]
        b.gather(src.astype(np.int32))
        pads = np.zeros((n, chunk), dtype=np.uint8)
        ended = np.full(n, -1, dtype=np.int64)
        won_any = np.zeros(n, dtype=bool)
        if game.openloop:                       # judged every SUB frames; the caller trims the last few
            v = np.zeros((n, len(game.addrs)), dtype=np.int32)
            for i in range(chunk):
                pads[:, i] = _pads_for(game, opt, i, v)
            for i in range(0, chunk, SUB):
                b.step(pads[:, i:i + SUB].astype(np.uint32))
                v = b.peek(game.addrs).astype(np.int32)
                score, over, won, place = game.judge(v)
                new = over & (ended < 0)
                ended[new] = min(i + SUB, chunk)
                won_any |= new & won
        for i in range(0 if game.openloop else chunk):
            v = b.peek(game.addrs).astype(np.int32)
            p = _pads_for(game, opt, i, v)
            p[ended >= 0] = 0
            pads[:, i] = p
            b.step(p)
            v = b.peek(game.addrs).astype(np.int32)
            score, over, won, place = game.judge(v)
            new = over & (ended < 0)
            ended[new] = i + 1
            won_any |= new & won
        frames += chunk
        score, over, won, place = game.judge(v)
        score = score.astype(np.float64)
        score[used:] = -np.inf
        score[(ended >= 0) & ~won_any] = -np.inf
        hist.append((np.r_[np.arange(M).repeat(K), np.zeros(n - used, dtype=np.int64)], opt.copy(), pads))
        if won_any[:used].any():
            c = np.flatnonzero(won_any[:used])
            best = c[np.lexsort((-score[c], ended[c]))[0]]
            return _result(hist, best, ended[best], game, frames - chunk, time.time() - t0, v[best])
        h = b.hash()
        order = np.argsort(-score, kind="stable")
        order = order[np.isfinite(score[order])]
        if not len(order):
            return None
        _, first = np.unique(h[order], return_index=True)
        order = order[np.sort(first)]
        ks = place[order]
        o2 = np.argsort(ks, kind="stable")
        starts = np.r_[0, np.flatnonzero(ks[o2][1:] != ks[o2][:-1]) + 1]
        rank = np.empty(len(order), dtype=np.int64)
        rank[o2] = np.arange(len(o2)) - np.repeat(starts, np.diff(np.r_[starts, len(o2)]))
        pick = np.r_[order[rank < per], order[rank >= per]][:M]
        surv = np.resize(pick, M)
        hist[-1] = (hist[-1][0], hist[-1][1], hist[-1][2], surv)
        if log and g % 10 == 0:
            bi = order[0]
            log(f"  frame {frames}: best score {score[bi]:.0f} places {len(np.unique(place[order]))} "
                f"lines {len(order)} ({time.time() - t0:.0f}s)")
    return None


def _result(hist, best, end, game, base, secs, v):
    plan, pads = [], []
    slot_console = best
    for gi in range(len(hist) - 1, -1, -1):
        parent_slot, opt, padbuf = hist[gi][:3]
        k = int(opt[slot_console])
        p = padbuf[slot_console]
        if gi == len(hist) - 1:
            p = p[:end]
        plan.append(k)
        pads.append(p)
        slot = slot_console // len(game.options)
        if gi:
            slot_console = int(hist[gi - 1][3][slot])
    plan.reverse(); pads.reverse()
    allpads = list(game.lead) + [int(x) for part in pads for x in part]
    return {"plan": plan, "pads": allpads, "frames": len(allpads), "secs": secs, "end": v}


def replay(core, game, plan, chunk, addrs_reader=None, stop=None):
    """Run a plan closed-loop on one console (any core with step(pad) and
    ram[addr]). Returns the pads played. stop(v) ends it early."""
    read = addrs_reader or (lambda: np.array([[core.ram[int(a)] for a in game.addrs]], dtype=np.int32))
    out = []
    for p in game.lead:
        core.step(p); out.append(p)
    for k in plan:
        for i in range(chunk):
            v = read()
            p = int(game.options[k](i, v)[0])
            core.step(p); out.append(p)
            if stop is not None and stop(read()[0]):
                return out
    return out


# ---------------------------------------------------------------- CPU pool
# The same search on a pool of single-console emulators (any libretro core),
# for the core a movie must finally sync on. Each worker builds its own core
# and game from `make` = (path of a Python file, function name, args): the
# function returns (core, game), core with save() -> bytes, load(bytes),
# step(pad) and ram[addr].

_W = {}


def _init(make):
    import importlib.util, sys as _s
    path, fn, args = make
    _s.path.insert(0, os.path.dirname(os.path.abspath(path)))
    spec = importlib.util.spec_from_file_location("_optgame", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    _W["core"], _W["game"] = getattr(mod, fn)(*args)


def _task(job):
    state, k, chunk = job
    core, game = _W["core"], _W["game"]
    core.load(state)
    ad = [int(a) for a in game.addrs]
    r = core.ram
    read = lambda: np.array([[r[a] for a in ad]], dtype=np.int32)
    pads, ended, won = [], -1, False
    for i in range(chunk):
        v = read()
        p = 0 if ended >= 0 else int(game.options[k](i, v)[0])
        core.step(p)
        pads.append(p)
        if ended < 0:
            v = read()
            _, over, w, _ = game.judge(v)
            if over[0]:
                ended, won = i + 1, bool(w[0])
    v = read()
    score, _, _, place = game.judge(v)
    h = hash(bytes(r[0:0x800]))
    return core.save(), v[0], float(score[0]), int(place[0]), h, pads, ended, won


def cpu_search(make, start, chunk, width=16, per=2, limit=3000, procs=12, log=print):
    """Beam over options on a pool of `procs` single-console cores, from the
    saved state `start` (bytes from the core's save()). Returns the same
    dict as search(), pads counted from `start`."""
    import multiprocessing as mp
    t0 = time.time()
    with mp.get_context("spawn").Pool(procs, initializer=_init, initargs=(make,)) as pool:
        _init(make)
        core, game = _W["core"], _W["game"]
        K = len(game.options)
        core.load(start)
        for p in game.lead:
            core.step(p)
        lines = [(core.save(), [], [])]          # state, pads, plan
        frames = len(game.lead)
        for g in range(limit // chunk + 1):
            jobs = [(st, k, chunk) for st, _, _ in lines for k in range(K)]
            res = pool.map(_task, jobs, chunksize=max(1, len(jobs) // (procs * 4)))
            frames += chunk
            cand = []
            for j, (st, v, score, place, h, pads, ended, won) in enumerate(res):
                li, k = divmod(j, K)
                if ended >= 0 and won:
                    cand.append((0, ended, -score, li, k, st, pads[:ended]))
                elif ended < 0 and np.isfinite(score):
                    cand.append((1, 0, -score, li, k, st, pads, place, h))
            wins = [c for c in cand if c[0] == 0]
            if wins:
                _, e, _, li, k, st, pads = min(wins, key=lambda c: (c[1], c[2]))
                allp = list(game.lead) + lines[li][1] + pads
                return {"plan": lines[li][2] + [k], "pads": allp, "frames": len(allp), "secs": time.time() - t0}
            cand.sort(key=lambda c: c[2])
            seen, count, keep, rest = set(), {}, [], []
            for c in cand:
                if c[8] in seen:
                    continue
                seen.add(c[8])
                if count.get(c[7], 0) < per:
                    count[c[7]] = count.get(c[7], 0) + 1
                    keep.append(c)
                else:
                    rest.append(c)
            pick = (keep + rest)[:width]
            if not pick:
                return None
            lines = [(c[5], lines[c[3]][1] + c[6], lines[c[3]][2] + [c[4]]) for c in pick]
            if log and g % 5 == 0:
                log(f"  frame {frames}: best score {-pick[0][2]:.0f}, {len(seen)} states ({time.time() - t0:.0f}s)")
    return None

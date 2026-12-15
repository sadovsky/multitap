#!/usr/bin/env python3
"""TAS search engine on top of a multitap batch.

A synchronous beam search over controller input. Every generation each
surviving state is forked, every fork holds some buttons for a few frames,
all forks run at once, and the survivors of the next generation are picked
by a game-specific score with two safeguards against the beam collapsing
onto one doomed line: identical machine states are merged, and survivors
are spread over "cells" (coarse descriptions of the situation, e.g. height
and power-up) so slower-but-different lines stay alive for a while.

The input history of every state is kept, so any state's path can be
written out as a movie (raw u32 per frame, or FM2 for FCEUX/BizHawk) and
replayed on other emulators. A search can be resumed from a movie.

    python/tas.py GAME.py ROM --gens 600 --out out/run
    python/tas.py GAME.py ROM --resume out/run.bin --trim 120 --gens 600 --out out/run2

Refining (--refine movie.bin) turns a movie that merely finishes into a
faster one. The movie is only used as a route: the list of stages it goes
through. Each stage is searched again from where the new movie stands, one
frame per decision by default, and ends on the first frame any state reaches
the next stage of the route. Because every state in a generation is at the
same frame, that first arrival is the fastest line the beam found.

    python/tas.py GAME.py ROM --refine out/run.bin --hold 1 --out out/run_fast

Polishing (--refine movie.bin --polish) is for a movie that is already
tight. One stage at a time is searched again from the movie's own state,
for at most as long as the movie takes there. Lines that arrive sooner are
each joined to the rest of the movie (with the join shifted by a few
frames either way) and played to the end; the change is kept only when the
whole movie then finishes sooner.

    python/tas.py GAME.py ROM --refine out/run.bin --polish --hold 1 --out out/run_polished
"""
import argparse
import base64
import hashlib
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import multitap as mt

A, B, SELECT, START, UP, DOWN, LEFT, RIGHT = 0x80, 0x40, 0x20, 0x10, 0x08, 0x04, 0x02, 0x01


# ---------------------------------------------------------------- movies

def write_fm2(path, rom_path, pads, comment="made with multitap"):
    """FCEUX movie from power-on. pads: one value per frame, pad1 | pad2 << 8."""
    data = open(rom_path, "rb").read()
    body = data[16 + (512 if data[6] & 4 else 0):]
    md5 = base64.b64encode(hashlib.md5(body).digest()).decode()

    def keys(p):
        # FM2 column order: Right Left Down Up sTart Select B A
        order = ((RIGHT, "R"), (LEFT, "L"), (DOWN, "D"), (UP, "U"), (START, "T"), (SELECT, "S"), (B, "B"), (A, "A"))
        return "".join(ch if p & bit else "." for bit, ch in order)

    with open(path, "w") as f:
        f.write("version 3\nemuVersion 22020\nrerecordCount 0\npalFlag 0\n")
        f.write("romFilename %s\n" % os.path.splitext(os.path.basename(rom_path))[0])
        f.write("romChecksum base64:%s\n" % md5)
        f.write("guid 00000000-0000-0000-0000-000000000000\nfourscore 0\nmicrophone 0\nport0 1\nport1 1\nport2 0\nFDS 0\nNewPPU 0\n")
        f.write("comment author %s\n" % comment)
        for p in pads:
            p = int(p)
            f.write("|%d|%s|%s||\n" % (1 if p & 0x10000 else 0, keys(p & 0xFF), keys((p >> 8) & 0xFF)))


def read_movie(path):
    return np.fromfile(path, dtype="<u4")


# ---------------------------------------------------------------- games

class Game:
    """What the search needs to know about a game."""
    name = "game"
    intro = []            # pads from power-on until the player has control
    actions = [0]         # button combinations the search may hold
    addrs = []            # CPU addresses the game reads its situation from

    # Route following (refining): the stage being played and the one to reach.
    target = None
    allowed = None

    def stage_of(self, v):
        """Stage number of every row of v (any integers; equal = same stage)."""
        return np.zeros(len(v), dtype=np.int64)

    def stage_name(self, st):
        return str(st)

    def goal(self, v):
        if self.target is None:
            return np.zeros(len(v), dtype=bool)
        return self.stage_of(v) == self.target

    def track(self, v, aux):
        return aux

    def judge(self, v, aux):
        """v: (n, len(addrs)) bytes. Returns (score, dead, cell, place):
        score - higher is better, compared between states of the same frame;
        dead  - states to discard;
        cell  - integer describing the situation, for diversity;
        place - integer describing situation and position, for exploration."""
        raise NotImplementedError

    def describe(self, v):
        return ""

    def done(self, v):
        """True when the state described by one row of bytes has finished the game."""
        return False


# Games are not part of this file. A game is a Python file with a Game
# subclass in it, named on the command line, or a name another script put
# into GAMES before calling main().
GAMES = {}


def load_game(name):
    if name in GAMES:
        return GAMES[name]()
    if not os.path.isfile(name):
        sys.exit("no such game: %s (give a .py file with a Game subclass)" % name)
    import importlib.util
    sys.modules.setdefault("tas", sys.modules[__name__])
    spec = importlib.util.spec_from_file_location("tas_game", name)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    found = [v for v in vars(mod).values()
             if isinstance(v, type) and issubclass(v, Game) and v is not Game and v.__module__ == "tas_game"]
    if not found:
        sys.exit("%s defines no Game subclass" % name)
    return found[-1]()



# ---------------------------------------------------------------- search

class Search:
    def __init__(self, rom_path, game, n=32768, hold=4, backend=None, seed=0, keep=0.25, per_cell=64,
                 window=48, repeat=0.6, explore=0.25, explore_stuck=0.75, patience=60):
        if backend is None:
            backend = mt.GPU if mt.gpu_available() else mt.CPU
        self.rom_path = rom_path
        self.game = game
        self.n = n
        self.hold = hold
        self.keep = keep            # fraction of the batch that survives a generation
        self.per_cell = per_cell    # most survivors sharing one (cell, score band)
        self.window = window        # score band width for diversity
        self.repeat = repeat        # chance a fork keeps doing what its parent did
        self.explore = explore      # share of survivors picked for novelty instead of score
        self.explore_stuck = explore_stuck
        self.patience = patience    # generations without progress before exploring harder
        self.visits = {}
        self.b = mt.Batch(rom_path, n, backend)
        self.rng = np.random.default_rng(seed)
        self.actions = np.asarray(game.actions, dtype=np.uint32)
        self.addrs = np.asarray(game.addrs, dtype=np.uint16)
        self.prefix = np.zeros(0, dtype=np.uint32)   # frames played before the search began
        self.parents = []
        self.acts = []
        self.src = np.zeros(n, dtype=np.int32)
        self.aux = np.zeros((n, getattr(game, 'aux_words', 1)), dtype=np.uint64)
        self.last = np.zeros(n, dtype=np.int64)
        self.frames_run = 0
        self.best_score = -1
        self.best_node = None
        self.stale = 0
        self.unique = 0
        self.alive = 0
        self.goal_keep = 0          # arrivals at the goal to keep with their states (polishing)

    # The batch always holds generation len(self.acts) - 1 after selection:
    # console i is a copy of the selected survivor self.src[i].

    def begin(self, movie=None):
        """Power on and play the intro (or a movie to resume from) on every console."""
        pads = np.asarray(self.game.intro if movie is None else movie, dtype=np.uint32)
        self.b.power()
        if len(pads):
            # Only one console needs to run it; the rest are copies.
            one = mt.Batch(self.rom_path, 1, mt.CPU)
            one.step(pads.reshape(1, -1))
            state = one.save(0)
            self.b.load(0, state)
        self.b.broadcast(0)
        self.prefix = pads
        self.prefixes = [pads]
        self.parents, self.acts = [], []
        self.src[:] = 0
        self.aux[:] = 0
        self.last[:] = 0
        self.best_score, self.best_node, self.stale = -1, None, 0
        self.goal_node = None
        self.goal_states = []

    def begin_states(self, prefixes, states):
        """Start from several states at once (all the same number of frames
        from power-on); prefixes[j] is the movie that leads to states[j]."""
        m = len(states)
        for j in range(m):
            self.b.load(j, states[j])
        src = (np.arange(self.n) % m).astype(np.int32)
        self.b.gather(src)
        self.prefix = prefixes[0]
        self.prefixes = list(prefixes)
        self.parents, self.acts = [], []
        self.src = src
        self.aux[:] = 0
        self.last[:] = 0
        self.best_score, self.best_node, self.stale = -1, None, 0
        self.goal_node = None
        self.goal_states = []

    def generation(self):
        n = self.n
        act = self.rng.integers(0, len(self.actions), n)
        keep_prev = self.rng.random(n) < self.repeat
        if self.acts:
            act = np.where(keep_prev, self.last, act)
        # Fork 0 of every survivor always repeats, fork 1 always holds action 0.
        pads = np.repeat(self.actions[act][:, None], self.hold, axis=1)
        self.b.step(pads)
        self.frames_run += n * self.hold
        v = self.b.peek(self.addrs)
        aux = self.game.track(v, self.aux)
        score, dead, cell, place = self.game.judge(v, aux)
        h = self.b.hash()
        _, first = np.unique(h, return_index=True)
        ok = np.zeros(n, dtype=bool)
        ok[first] = True
        ok &= ~dead
        idx = np.nonzero(ok)[0]
        self.alive = int((~dead).sum())
        self.unique = len(idx)
        self.parents.append(self.src.copy())
        self.acts.append(act.astype(np.uint8))
        at_goal = self.game.goal(v) & ~dead
        if at_goal.any():
            i = int(np.argmax(np.where(at_goal, score, score.min() - 1)))
            self.goal_node = (len(self.acts) - 1, i)
            self.goal_v = v[i].copy()
            if self.goal_keep:
                # Distinct arrivals with their machine states, best score first.
                cand = np.nonzero(at_goal & ok)[0]
                cand = cand[np.argsort(-score[cand], kind="stable")][:self.goal_keep]
                self.goal_states = [(len(self.acts) - 1, int(j), self.b.save(int(j))) for j in cand]
        if len(idx) == 0:
            return None
        s = score[idx]
        top = s.max()
        k = max(1, min(len(idx), int(n * self.keep)))
        # Part of the beam goes to exploration: states in rarely seen places,
        # whatever their score. The share grows while the score is stuck.
        share = self.explore if self.stale < self.patience else self.explore_stuck
        k_explore = int(k * share)
        # 1. By score, with diversity: within each (cell, score band) only the best few.
        band = (top - s) // self.window
        key = cell[idx] * 4096 + np.minimum(band, 4095)
        order = np.lexsort((self.rng.random(len(idx)), -s, key))
        ks = key[order]
        start = np.r_[True, ks[1:] != ks[:-1]]
        group_start = np.maximum.accumulate(np.where(start, np.arange(len(ks)), 0))
        rank = np.arange(len(ks)) - group_start
        chosen = order[rank < self.per_cell]
        chosen = chosen[np.lexsort((self.rng.random(len(chosen)), -s[chosen]))]
        by_score = chosen[:k - k_explore]
        # 2. By novelty: fewest earlier visits to the place first, a few per place.
        pl = place[idx]
        seen = np.fromiter((self.visits.get(int(p), 0) for p in pl), dtype=np.int64, count=len(pl))
        order = np.lexsort((self.rng.random(len(idx)), pl))
        ps = pl[order]
        start = np.r_[True, ps[1:] != ps[:-1]]
        group_start = np.maximum.accumulate(np.where(start, np.arange(len(ps)), 0))
        rank = np.empty(len(idx), dtype=np.int64)
        rank[order] = np.arange(len(ps)) - group_start
        taken = np.zeros(len(idx), dtype=bool)
        taken[by_score] = True
        cand = np.nonzero(~taken)[0]
        cand = cand[np.lexsort((self.rng.random(len(cand)), seen[cand] + 8 * rank[cand]))]
        by_novelty = cand[:k_explore]
        picked = np.concatenate([by_score, by_novelty])
        up, uc = np.unique(pl[picked], return_counts=True)
        for p, c in zip(up.tolist(), uc.tolist()):
            self.visits[p] = self.visits.get(p, 0) + c
        survivors = idx[picked]
        k = len(survivors)
        src = survivors[np.arange(n) % k].astype(np.int32)
        best = int(survivors[0])
        if score[best] > self.best_score:
            self.best_score = int(score[best])
            self.best_node = (len(self.acts) - 1, best)
            self.stale = 0
        else:
            self.stale += 1
        self.last_best = (len(self.acts) - 1, best, v[best].copy(), int(score[best]))
        self.b.gather(src)
        self.src = src
        self.aux = aux[src]
        self.last = act[src]
        return int(score[best])

    def path(self, node=None):
        """Pads per frame from power-on for a node (default: best ever)."""
        gen, i = node if node is not None else self.best_node
        out = []
        while gen >= 0:
            out.append(int(self.actions[self.acts[gen][i]]))
            i = int(self.parents[gen][i])
            gen -= 1
        out.reverse()
        return np.concatenate([self.prefixes[i], np.repeat(np.array(out, dtype=np.uint32), self.hold)])

    def rewind(self, generations):
        """Go back: restart from the path to the best score so far, cut short."""
        movie = self.path(self.best_node if self.best_node is not None else self.last_best[:2])
        cut = max(len(self.prefix), len(movie) - generations * self.hold)
        self.begin(movie[:cut])


def trim_idle(pads):
    return pads


def verify(rom_path, pads, addrs, core="mesen"):
    """Replay on a reference emulator; returns the bytes at addrs afterwards."""
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools"))
    from refcore import RefCore
    r = RefCore(rom_path, core)
    for p in pads:
        r.step(int(p))
    ram = np.frombuffer(r.ram, dtype=np.uint8)
    return np.array([ram[a] for a in addrs], dtype=np.uint8)


class Pilot:
    """Runs generations, going back when every path died or progress stopped."""

    def __init__(self, search, stale, back):
        self.s = search
        self.stale = stale
        self.first_back = back
        self.back = back
        self.record = -1
        self.rewinds = 0
        self.gens = 0

    def step(self, quiet=False):
        """One generation. Returns the best score, or None after a rewind."""
        s = self.s
        self.gens += 1
        best = s.generation()
        if s.goal_node is not None:
            return best
        if best is None or s.stale >= self.stale:
            self.rewinds += 1
            if not quiet:
                print("gen %d: %s; rewinding %d generations" %
                      (self.gens, "every path died" if best is None else "no progress", self.back), flush=True)
            s.rewind(self.back)
            self.back = min(self.back * 2, 1920)
            return None
        if best > self.record:
            if self.record >= 0:
                self.back = self.first_back
            self.record = best
        return best


def route_of(rom_path, game, pads, settle=60, with_done=False):
    """Stages a movie goes through: [(stage, first frame in it)], plus every
    stage value seen on the way (some last only a few frames mid-transition).
    with_done: also the first frame after which the game is finished (or None)."""
    one = mt.Batch(rom_path, 1, mt.CPU)
    one.power()
    addrs = np.asarray(game.addrs, dtype=np.uint16)
    raw = np.zeros(len(pads), dtype=np.int64)
    done_at = None
    for f in range(len(pads)):
        one.step(pads[f:f + 1].reshape(1, -1))
        v = one.peek(addrs)
        raw[f] = game.stage_of(v)[0]
        if done_at is None and game.done(v[0]):
            done_at = f
    change = np.nonzero(np.r_[True, raw[1:] != raw[:-1]])[0]
    ends = np.r_[change[1:], len(raw)]
    route = []
    for a, b in zip(change.tolist(), ends.tolist()):
        if (b - a >= settle or b == len(raw)) and (not route or route[-1][0] != raw[a]):
            route.append((int(raw[a]), a))
    if with_done:
        return route, raw, done_at
    return route, raw


def refine(a, game):
    old = read_movie(a.refine)
    print("reading the route from %s (%d frames)" % (a.refine, len(old)), flush=True)
    route, raw = route_of(a.rom, game, old)
    if a.stages:
        route = route[:a.stages + 1]
    scale = 4.0 / a.hold
    s = Search(a.rom, game, n=a.n, hold=a.hold, backend=mt.CPU if a.cpu else None, seed=a.seed,
               per_cell=a.per_cell, window=a.window, keep=a.keep,
               repeat=1 - 0.4 / scale, patience=int(60 * scale))
    movie = np.asarray(game.intro, dtype=np.uint32)
    t0 = time.time()
    total_old = total_new = 0
    v = None
    for k in range(len(route) - 1):
        stage, f0 = route[k]
        target, f1 = route[k + 1]
        old_len = f1 - f0
        game.target = target
        game.allowed = np.unique(np.r_[raw[f0:f1 + 1], target])
        s.visits = {}
        s.begin(movie)
        start = len(movie) if k else 0
        pilot = Pilot(s, int(a.stale * scale), int(a.back * scale))
        limit = max(4000, 30 * old_len) // a.hold
        while s.goal_node is None and pilot.gens < limit:
            pilot.step(quiet=True)
        if s.goal_node is None:
            print("%s: no way to %s found in %d generations; stopping here" %
                  (game.stage_name(stage), game.stage_name(target), pilot.gens), flush=True)
            break
        movie = s.path(s.goal_node)
        v = s.goal_v
        new_len = len(movie) - start
        total_old += old_len
        total_new += new_len
        print("%-18s -> %-18s old %5d  new %5d  (%+d)   %d rewinds, %.0f s" %
              (game.stage_name(stage), game.stage_name(target), old_len, new_len, new_len - old_len,
               pilot.rewinds, time.time() - t0), flush=True)
        movie.astype("<u4").tofile(a.out + ".bin")
    game.target = game.allowed = None
    print("total: old %d frames, new %d frames (%+d)" % (total_old, total_new, total_new - total_old))
    if v is None:
        return
    movie.astype("<u4").tofile(a.out + ".bin")
    write_fm2(a.out + ".fm2", a.rom, np.concatenate([np.zeros(1, dtype=np.uint32), movie]))
    print("wrote %s.bin and %s.fm2 (%d frames from power-on)" % (a.out, a.out, len(movie)))
    got = verify(a.rom, movie, game.addrs)
    print("Mesen replay: %s  [%s]" % (game.describe(got), "MATCH" if (got == v).all() else "DIFFERENT"))


def movie_cost(pads, win):
    """How long a movie is: its last input up to the win, then the win itself."""
    nz = np.nonzero(pads[:win + 1])[0]
    return (int(nz[-1]) if len(nz) else 0, int(win))


def polish(a, game):
    # The game may finish some time after the last input: idle frames behind.
    cur = np.r_[read_movie(a.refine), np.zeros(a.idle, dtype=np.uint32)].astype(np.uint32)
    scale = 4.0 / a.hold
    s = Search(a.rom, game, n=a.n, hold=a.hold, backend=mt.CPU if a.cpu else None, seed=a.seed,
               per_cell=a.per_cell, window=a.window, keep=a.keep,
               repeat=1 - 0.4 / scale, patience=int(60 * scale))
    s.goal_keep = a.arrivals
    shifts = list(range(-a.shift, a.shift + 1))
    ev = mt.Batch(a.rom, a.arrivals * len(shifts), s.b.backend)
    addrs = np.asarray(game.addrs, dtype=np.uint16)
    t0 = time.time()
    print("reading the route from %s (%d frames)" % (a.refine, len(cur)), flush=True)
    route, raw, win = route_of(a.rom, game, cur, with_done=True)
    if win is None:
        print("the movie does not finish the game here; nothing to polish")
        return
    cost = first_cost = movie_cost(cur, win)
    print("%d stages; last input at frame %d, finished after frame %d" % (len(route) - 1, cost[0], win), flush=True)

    def join(heads, states, tail, saved):
        """Play every arrival on into the rest of the movie, the join moved a
        few frames either way. Returns the joined movie that finishes first."""
        cands = [(h, tail[d:] if d >= 0 else np.r_[np.zeros(-d, dtype=np.uint32), tail], st, d)
                 for h, st in zip(heads, states) for d in shifts]
        n0 = len(heads[0])
        budget = win - n0                       # tail frames that still finish sooner than now
        if budget <= 0:
            return None
        pads = np.zeros((ev.n, budget), dtype=np.uint32)
        for j in range(ev.n):
            c = cands[j] if j < len(cands) else cands[0]
            ev.load(j, c[2])
            if j < len(cands):
                m = min(len(c[1]), budget)
                pads[j, :m] = c[1][:m]
        fine = min(budget, saved + 2 * a.shift + 24)
        if budget > fine:
            ev.step(pads[:, :budget - fine])
        for f in range(budget - fine, budget):
            ev.step(pads[:, f:f + 1])
            v = ev.peek(addrs)
            for j in range(len(cands)):
                if game.done(v[j]):
                    return np.concatenate([cands[j][0], cands[j][1]]).astype(np.uint32), cands[j][3]
        return None

    def trim_end(heads, state, at):
        """The last stage: how early can the input stop and the game still be
        won? Each head is replayed from `state` (frame `at`) with its input
        cut at every point of its last ev.n frames, idle after."""
        best = None
        for h in heads:
            body = h[at:]
            L = len(body) + a.idle
            pads = np.zeros((ev.n, L), dtype=np.uint32)
            cuts = [max(0, len(body) - j) for j in range(ev.n)]
            for j, c in enumerate(cuts):
                ev.load(j, state)
                pads[j, :c] = body[:c]
            won = [None] * ev.n
            for f in range(L):
                ev.step(pads[:, f:f + 1])
                if f + ev.n + 8 < len(body):
                    continue
                v = ev.peek(addrs)
                for j in range(ev.n):
                    if won[j] is None and game.done(v[j]):
                        won[j] = f
                if all(w is not None for w in won):
                    break
            for j, c in enumerate(cuts):
                if won[j] is None:
                    continue
                m = np.r_[h[:at], pads[j]].astype(np.uint32)
                key = movie_cost(m, at + won[j])
                if best is None or key < best[0]:
                    best = (key, m)
        return None if best is None else (best[1], 0)

    order = [int(x) for x in a.only.split(",")] if a.only else \
        list(range(a.first, len(route) - 1 if not a.stages else min(len(route) - 1, a.first + a.stages)))
    for k in order:
        if k >= len(route) - 1:
            continue
        name = "%2d %-18s" % (k, game.stage_name(route[k][0]))
        heads = states = None
        note = "nothing sooner"
        kk = k
        for depth in range(a.chain + 1):
            if kk >= len(route) - 1:
                break
            stage, f0 = route[kk]
            kk = min(kk + (a.span if depth == 0 else 1), len(route) - 1)
            target, f1 = route[kk]
            game.target = target
            game.allowed = np.unique(np.r_[raw[f0:f1 + 1], target])
            s.visits = {}
            if depth == 0:
                s.begin(cur[:f0 + 1])
                at = f0 + 1
                state0, at0 = s.b.save(0), at
            else:
                s.begin_states(heads, states)
                at = len(heads[0])
            gens = 0
            while s.goal_node is None and at + (gens + 1) * a.hold < f1 + 1:
                gens += 1
                if s.generation() is None and s.goal_node is None:
                    break
            if s.goal_node is None:
                if depth:
                    note += "; then no way to %s in time" % game.stage_name(target)
                break
            heads = [s.path((g, i)) for g, i, st in s.goal_states]
            states = [st for g, i, st in s.goal_states]
            saved = f1 + 1 - len(heads[0])
            note = ("%d sooner at %s" % (saved, game.stage_name(target))) if depth == 0 else \
                note + ", %d sooner at %s" % (saved, game.stage_name(target))
            if kk == len(route) - 1:
                got = trim_end(heads[:3], state0, at0)
            else:
                got = join(heads, states, cur[f1 + 1:], saved)
            if got is None:
                continue
            new, d = got
            r2, raw2, win2 = route_of(a.rom, game, new, with_done=True)
            if win2 is None or [x[0] for x in r2] != [x[0] for x in route]:
                note += " (a joined movie did not check out)"
                continue
            cost2 = movie_cost(new, win2)
            if cost2 >= cost:
                note += " (joined: last input %d, finished %d: not shorter)" % cost2
                continue
            note += "; KEPT: last input %d (%+d), finished after frame %d (%+d)" % (
                cost2[0], cost2[0] - cost[0], win2, win2 - win)
            cur, route, raw, win, cost = new, r2, raw2, win2, cost2
            cur.astype("<u4").tofile(a.out + ".bin")
            break
        print("%s %s   (%.0f s)" % (name, note, time.time() - t0), flush=True)
    game.target = game.allowed = None
    cur.astype("<u4").tofile(a.out + ".bin")
    write_fm2(a.out + ".fm2", a.rom, np.concatenate([np.zeros(1, dtype=np.uint32), cur]))
    print("last input at frame %d, was %d (%+d); finished after frame %d, was %d; wrote %s.bin and %s.fm2" %
          (cost[0], first_cost[0], cost[0] - first_cost[0], win, first_cost[1], a.out, a.out))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("game", help="a .py file with a Game subclass (or a registered name)")
    ap.add_argument("rom")
    ap.add_argument("--n", type=int, default=32768)
    ap.add_argument("--hold", type=int, default=4)
    ap.add_argument("--gens", type=int, default=500, help="generations to run; 0 = until the game is finished")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--per-cell", type=int, default=64)
    ap.add_argument("--window", type=int, default=48)
    ap.add_argument("--keep", type=float, default=0.25)
    ap.add_argument("--stop-score", type=int, help="stop once the best score reaches this")
    ap.add_argument("--stale", type=int, default=120, help="generations without progress before rewinding")
    ap.add_argument("--back", type=int, default=60, help="generations to go back on the first rewind")
    ap.add_argument("--refine", help="movie (.bin) whose route to follow, searching each stage again for speed")
    ap.add_argument("--stages", type=int, default=0, help="with --refine: only N stages")
    ap.add_argument("--polish", action="store_true",
                    help="with --refine: keep the movie, replace a stage only when the whole movie finishes sooner")
    ap.add_argument("--first", type=int, default=0, help="with --polish: stage to start at")
    ap.add_argument("--arrivals", type=int, default=64, help="with --polish: arrivals tried per stage")
    ap.add_argument("--only", help="with --polish: stage numbers to try, e.g. 6,12,41")
    ap.add_argument("--span", type=int, default=1,
                    help="with --polish: stages searched as one (the goal is the stage N further on)")
    ap.add_argument("--chain", type=int, default=3,
                    help="with --polish: stages searched on after a faster arrival whose join fails")
    ap.add_argument("--idle", type=int, default=600, help="with --polish: idle frames added behind the movie")
    ap.add_argument("--shift", type=int, default=3, help="with --polish: frames the join may move either way")
    ap.add_argument("--resume", help="movie (.bin) to continue from")
    ap.add_argument("--trim", type=int, default=0, help="frames to cut from the end of the resumed movie")
    ap.add_argument("--out", default="out/tas")
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--every", type=int, default=25)
    a = ap.parse_args()
    game = load_game(a.game)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    if a.refine:
        (polish if a.polish else refine)(a, game)
        return
    s = Search(a.rom, game, n=a.n, hold=a.hold, backend=mt.CPU if a.cpu else None, seed=a.seed,
               per_cell=a.per_cell, window=a.window, keep=a.keep)
    movie = None
    if a.resume:
        movie = read_movie(a.resume)
        if a.trim:
            movie = movie[:len(movie) - a.trim]
    s.begin(movie)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    t0 = time.time()
    pilot = Pilot(s, a.stale, a.back)
    g = -1
    while a.gens == 0 or g + 1 < a.gens:
        g += 1
        best = pilot.step()
        if best is None:
            continue
        if (g + 1) % a.every == 0:
            gen, i, v, sc = s.last_best
            print("gen %5d frame %6d  %-40s alive %6d unique %6d  %.0f frames/s" %
                  (g + 1, len(s.prefix) + len(s.acts) * s.hold, game.describe(v), s.alive, s.unique,
                   s.frames_run / (time.time() - t0)), flush=True)
            s.path((gen, i)).astype("<u4").tofile(a.out + ".bin")
        if game.done(s.last_best[2]):
            print("the game is finished at generation %d" % (g + 1), flush=True)
            break
        if a.stop_score is not None and best >= a.stop_score:
            print("reached the target score at generation %d" % (g + 1), flush=True)
            break
    gen, i, v, sc = s.last_best
    pads = s.path((gen, i))
    pads.astype("<u4").tofile(a.out + ".bin")
    # FCEUX starts counting one frame earlier than Mesen/Nestopia do (checked
    # against the FCEUmm core), so its movie gets one idle frame in front.
    write_fm2(a.out + ".fm2", a.rom, np.concatenate([np.zeros(1, dtype=np.uint32), pads]))
    print("final: %s after %d frames from power-on (%d rewinds); wrote %s.bin and %s.fm2" %
          (game.describe(v), len(pads), pilot.rewinds, a.out, a.out))
    got = verify(a.rom, pads, game.addrs)
    print("Mesen replay: %s  [%s]" % (game.describe(got), "MATCH" if (got == v).all() else "DIFFERENT"))


if __name__ == "__main__":
    main()

"""multitap: many NES states in parallel, on the GPU (CUDA) or CPU threads.

    import multitap as mt
    b = mt.Batch("game.nes", 4096)            # 4096 consoles at power-on, on the GPU if there is one
    pads = np.zeros((4096, 60), np.uint32)    # one row per console, one column per frame
    b.step(pads)                              # every console runs its 60 frames
    b.peek([0x00D8, 0x0756])                  # -> uint8 array (4096, 2)
    b.gather(best_index[np.arange(4096) % k]) # keep the best states, duplicated
    img = b.render(0)                         # 240x256x3 picture of console 0's next frame

    nes = mt.Core("game.nes")                 # one console, same shape as the libretro core.py wrappers
    nes.step(mt.RIGHT | mt.A); s = nes.save(); nes.load(s); nes.ram[0xd8]

Pad values: pad 1 in bits 0-7, pad 2 in bits 8-15, bit 16 = press Reset
before the frame. A=80 B=40 Select=20 Start=10 Up=08 Down=04 Left=02 Right=01.
"""
import ctypes as C
import os

import numpy as np

A, B, SELECT, START, UP, DOWN, LEFT, RIGHT = 0x80, 0x40, 0x20, 0x10, 8, 4, 2, 1
RESET = 1 << 16
CPU, GPU = 0, 1

_here = os.path.dirname(os.path.abspath(__file__))
_lib = None


def _load():
    global _lib
    if _lib is not None:
        return _lib
    path = os.environ.get("MULTITAP_LIB") or os.path.join(_here, "..", "build", "libmultitap.so")
    lib = C.CDLL(path)
    V, I, P = C.c_void_p, C.c_int, C.c_void_p
    sig = {
        "mt_error": (C.c_char_p, []),
        "mt_gpu_available": (I, []),
        "mt_rom_load": (V, [C.c_char_p]),
        "mt_rom_from_bytes": (V, [C.c_char_p, C.c_size_t, C.c_char_p]),
        "mt_rom_free": (None, [V]),
        "mt_rom_mapper": (I, [V]),
        "mt_rom_crc": (C.c_uint32, [V]),
        "mt_batch_new": (V, [V, I, I]),
        "mt_batch_free": (None, [V]),
        "mt_batch_size": (I, [V]),
        "mt_state_size": (C.c_size_t, [V]),
        "mt_power": (None, [V]),
        "mt_step": (I, [V, P, I]),
        "mt_peek": (I, [V, P, I, P]),
        "mt_ram": (I, [V, P]),
        "mt_hash": (I, [V, P]),
        "mt_polled": (I, [V, P]),
        "mt_gather": (I, [V, P]),
        "mt_broadcast": (I, [V, I]),
        "mt_save": (I, [V, I, P]),
        "mt_load": (I, [V, I, P]),
        "mt_save_all": (I, [V, P]),
        "mt_load_all": (I, [V, P]),
        "mt_render": (I, [V, I, C.c_uint32, P, I]),
    }
    for name, (res, args) in sig.items():
        f = getattr(lib, name)
        f.restype, f.argtypes = res, args
    _lib = lib
    return lib


def _check(rc):
    if rc != 0:
        raise RuntimeError(_load().mt_error().decode())


def gpu_available():
    return bool(_load().mt_gpu_available())


class Rom:
    def __init__(self, path):
        lib = _load()
        self.path = path
        self.h = lib.mt_rom_load(os.fsencode(path))
        if not self.h:
            raise RuntimeError(lib.mt_error().decode())
        self.mapper = lib.mt_rom_mapper(self.h)
        self.crc = lib.mt_rom_crc(self.h)

    def __del__(self):
        if getattr(self, "h", None) and _lib is not None:
            _lib.mt_rom_free(self.h)
            self.h = None


class Batch:
    """N consoles running one ROM. backend: GPU, CPU, or None for GPU when available."""

    def __init__(self, rom, n, backend=None):
        lib = _load()
        self.rom = rom if isinstance(rom, Rom) else Rom(rom)
        if backend is None:
            backend = GPU if gpu_available() else CPU
        self.backend = backend
        self.n = n
        self.h = lib.mt_batch_new(self.rom.h, n, backend)
        if not self.h:
            raise RuntimeError(lib.mt_error().decode())
        self.state_size = lib.mt_state_size(self.h)

    def __del__(self):
        if getattr(self, "h", None) and _lib is not None:
            _lib.mt_batch_free(self.h)
            self.h = None

    def power(self):
        """Every console back to power-on."""
        _lib.mt_power(self.h)

    def step(self, pads=0):
        """Advance every console. pads: a scalar (one frame, same input), an
        array of n (one frame each) or an array (n, frames)."""
        p = np.asarray(pads, dtype=np.uint32)
        if p.ndim == 0:
            p = np.full((self.n, 1), p, dtype=np.uint32)
        elif p.ndim == 1:
            p = p.reshape(self.n, 1)
        if p.shape[0] != self.n:
            raise ValueError("pads must have one row per console")
        p = np.ascontiguousarray(p)
        _check(_lib.mt_step(self.h, p.ctypes.data, p.shape[1]))

    def peek(self, addrs):
        """Bytes at CPU addresses, shape (n, len(addrs))."""
        a = np.ascontiguousarray(addrs, dtype=np.uint16)
        out = np.empty((self.n, len(a)), dtype=np.uint8)
        _check(_lib.mt_peek(self.h, a.ctypes.data, len(a), out.ctypes.data))
        return out

    def ram(self):
        """The 2K RAM of every console, shape (n, 2048)."""
        out = np.empty((self.n, 0x800), dtype=np.uint8)
        _check(_lib.mt_ram(self.h, out.ctypes.data))
        return out

    def hash(self):
        """A 64-bit hash of each console's registers, RAM and cartridge RAM."""
        out = np.empty(self.n, dtype=np.uint64)
        _check(_lib.mt_hash(self.h, out.ctypes.data))
        return out

    def polled(self):
        """True where the console read a controller in its last frame (False = lag frame)."""
        out = np.empty(self.n, dtype=np.uint8)
        _check(_lib.mt_polled(self.h, out.ctypes.data))
        return out.astype(bool)

    def gather(self, src):
        """Console i becomes a copy of what console src[i] was."""
        s = np.ascontiguousarray(src, dtype=np.int32)
        if s.shape != (self.n,):
            raise ValueError("src must have one index per console")
        _check(_lib.mt_gather(self.h, s.ctypes.data))

    def broadcast(self, index=0):
        """Every console becomes a copy of console `index`."""
        _check(_lib.mt_broadcast(self.h, index))

    def save(self, index):
        buf = np.empty(self.state_size, dtype=np.uint8)
        _check(_lib.mt_save(self.h, index, buf.ctypes.data))
        return buf

    def load(self, index, state):
        s = np.ascontiguousarray(state, dtype=np.uint8)
        if s.size != self.state_size:
            raise ValueError("state has the wrong size for this ROM")
        _check(_lib.mt_load(self.h, index, s.ctypes.data))

    def save_all(self):
        buf = np.empty(self.n * self.state_size, dtype=np.uint8)
        _check(_lib.mt_save_all(self.h, buf.ctypes.data))
        return buf

    def load_all(self, states):
        s = np.ascontiguousarray(states, dtype=np.uint8)
        if s.size != self.n * self.state_size:
            raise ValueError("states have the wrong size for this batch")
        _check(_lib.mt_load_all(self.h, s.ctypes.data))

    def render(self, index=0, pad=0, advance=False):
        """Picture (240, 256, 3 uint8) of console `index` running one frame with `pad`.
        The console itself only moves if advance is True."""
        out = np.empty((240, 256, 3), dtype=np.uint8)
        _check(_lib.mt_render(self.h, index, pad, out.ctypes.data, 1 if advance else 0))
        return out


class Core:
    """One console with the interface of the libretro core.py wrappers."""

    def __init__(self, rom, video=False, backend=CPU):
        self.b = Batch(rom, 1, backend)
        self.frame = 0
        self.want_video = video
        self._img = None

    @property
    def ram(self):
        return self.b.ram()[0]

    def peek(self, addr):
        return int(self.b.peek([addr])[0, 0])

    def step(self, pad=0):
        if self.want_video:
            self._img = self.b.render(0, pad, advance=True)
        else:
            self.b.step(pad)
        self.frame += 1

    def run(self, pads):
        pads = np.asarray(list(pads), dtype=np.uint32)
        if len(pads):
            self.b.step(pads.reshape(1, -1))
        self.frame += len(pads)

    def save(self):
        return (self.b.save(0), self.frame)

    def load(self, state):
        self.b.load(0, state[0])
        self.frame = state[1]

    def reset(self):
        self.b.power()
        self.frame = 0

    def image(self):
        """Picture of the last frame stepped with video=True, else of the next frame."""
        return self._img if self._img is not None else self.b.render(0)

    def shot(self, path):
        from PIL import Image
        Image.fromarray(self.image()).save(path)

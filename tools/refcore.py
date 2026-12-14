"""A libretro NES core driven with ctypes, used as the reference to compare
multitap against (Mesen by default). One core per process: libretro cores keep
their state in globals."""
import ctypes as C
import os

# Where the <name>_libretro.so cores are: $MULTITAP_CORES, or a "cores"
# directory (or link) at the top of the repository.
DATA = os.environ.get("MULTITAP_CORES") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "cores")
A, B, SELECT, START, UP, DOWN, LEFT, RIGHT = 0x80, 0x40, 0x20, 0x10, 8, 4, 2, 1
_ID = {0: B, 2: SELECT, 3: START, 4: UP, 5: DOWN, 6: LEFT, 7: RIGHT, 8: A}
VARS = {
    b"mesen_ramstate": b"All 0s (Default)",
    b"mesen_region": b"NTSC",
    b"mesen_overclock": b"None",
    b"mesen_nospritelimit": b"disabled",
    b"fceumm_ramstate": b"fill $00",
    b"fceumm_region": b"NTSC",
    b"fceumm_nospritelimit": b"disabled",
    b"fceumm_overclocking": b"disabled",
}


class _GameInfo(C.Structure):
    _fields_ = [("path", C.c_char_p), ("data", C.c_void_p), ("size", C.c_size_t), ("meta", C.c_char_p)]


class _Variable(C.Structure):
    _fields_ = [("key", C.c_char_p), ("value", C.c_char_p)]


class RefCore:
    def __init__(self, rom, core="mesen", video=False):
        path = core if os.path.sep in core else os.path.join(DATA, core + "_libretro.so")
        self.lib = lib = C.CDLL(path)
        self.pad = 0
        self.asked = []
        self.want_video = video
        self.frame_buf = None
        self.fmt = 0
        self._keep = []
        ENV = C.CFUNCTYPE(C.c_bool, C.c_uint, C.c_void_p)
        VID = C.CFUNCTYPE(None, C.c_void_p, C.c_uint, C.c_uint, C.c_size_t)
        AUD = C.CFUNCTYPE(None, C.c_int16, C.c_int16)
        AUDB = C.CFUNCTYPE(C.c_size_t, C.c_void_p, C.c_size_t)
        POLL = C.CFUNCTYPE(None)
        STATE = C.CFUNCTYPE(C.c_int16, C.c_uint, C.c_uint, C.c_uint, C.c_uint)

        def env(cmd, data):
            cmd &= 0xFFFF
            if cmd == 10:
                self.fmt = C.cast(data, C.POINTER(C.c_int))[0]
                return True
            if cmd == 15:
                v = C.cast(data, C.POINTER(_Variable))
                self.asked.append(v[0].key)
                val = VARS.get(v[0].key)
                if val is None:
                    return False
                buf = C.create_string_buffer(val)
                self._keep.append(buf)
                v[0].value = C.cast(buf, C.c_char_p)
                return True
            if cmd == 17:
                C.cast(data, C.POINTER(C.c_bool))[0] = False
                return True
            if cmd == 9:  # system directory
                buf = C.create_string_buffer(b"/tmp")
                self._keep.append(buf)
                C.cast(data, C.POINTER(C.c_char_p))[0] = C.cast(buf, C.c_char_p)
                return True
            return False

        def vid(data, w, h, pitch):
            if self.want_video and data:
                self.frame_buf = (C.string_at(data, pitch * h), w, h, pitch)

        def state(port, dev, idx, i):
            if port > 1 or dev != 1:
                return 0
            p = (self.pad >> (8 * port)) & 0xFF
            if i == 256:
                return sum(1 << k for k, bit in _ID.items() if p & bit)
            return 1 if p & _ID.get(i, 0) else 0

        self._cbs = (ENV(env), VID(vid), AUD(lambda l, r: None), AUDB(lambda d, n: n), POLL(lambda: None), STATE(state))
        lib.retro_set_environment(self._cbs[0])
        lib.retro_init()
        lib.retro_set_video_refresh(self._cbs[1])
        lib.retro_set_audio_sample(self._cbs[2])
        lib.retro_set_audio_sample_batch(self._cbs[3])
        lib.retro_set_input_poll(self._cbs[4])
        lib.retro_set_input_state(self._cbs[5])
        self._rom = open(rom, "rb").read()
        info = _GameInfo(os.path.abspath(rom).encode(), C.cast(C.c_char_p(self._rom), C.c_void_p), len(self._rom), None)
        lib.retro_load_game.restype = C.c_bool
        if not lib.retro_load_game(C.byref(info)):
            raise RuntimeError("core refused the ROM")
        lib.retro_set_controller_port_device(0, 1)
        lib.retro_set_controller_port_device(1, 1)
        lib.retro_get_memory_data.restype = C.c_void_p
        lib.retro_get_memory_size.restype = C.c_size_t
        n = lib.retro_get_memory_size(2)
        self.ram = (C.c_uint8 * n).from_address(lib.retro_get_memory_data(2))

    def step(self, pad=0):
        self.pad = pad & 0xFFFF
        self.lib.retro_run()

    def serialize(self):
        """The core's save state as bytes."""
        self.lib.retro_serialize_size.restype = C.c_size_t
        self.lib.retro_serialize.restype = C.c_bool
        n = self.lib.retro_serialize_size()
        buf = C.create_string_buffer(n)
        if not self.lib.retro_serialize(buf, C.c_size_t(n)):
            raise RuntimeError("serialize failed")
        return buf.raw

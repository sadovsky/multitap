/* multitap: run many NES states in parallel (GPU or CPU threads).
 *
 * A batch holds N independent consoles running the same ROM. Pad values are
 * pad1 | pad2 << 8 with bit 16 = press Reset before the frame; pad bits are
 * A=80 B=40 Select=20 Start=10 Up=08 Down=04 Left=02 Right=01.
 */
#pragma once
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

typedef struct mt_rom mt_rom;
typedef struct mt_batch mt_batch;

enum { MT_CPU = 0, MT_GPU = 1 };

/* Last error message of a failed call (thread-local). */
const char* mt_error(void);
int mt_gpu_available(void);

mt_rom* mt_rom_load(const char* path);
mt_rom* mt_rom_from_bytes(const uint8_t* data, size_t len, const char* name);
void mt_rom_free(mt_rom* rom);
int mt_rom_mapper(const mt_rom* rom);
uint32_t mt_rom_crc(const mt_rom* rom);

/* N consoles at power-on. */
mt_batch* mt_batch_new(mt_rom* rom, int n, int backend);
void mt_batch_free(mt_batch* b);
int mt_batch_size(const mt_batch* b);
/* Bytes of one saved state. */
size_t mt_state_size(const mt_batch* b);

/* Put every console back to power-on. */
void mt_power(mt_batch* b);

/* Advance every console `frames` frames. pads[i * frames + f] is console i's
 * input on its f-th frame. */
int mt_step(mt_batch* b, const uint32_t* pads, int frames);

/* out[i * count + k] = byte at CPU address addrs[k] of console i (RAM, cartridge RAM, ROM). */
int mt_peek(mt_batch* b, const uint16_t* addrs, int count, uint8_t* out);
/* out[i * 2048 ..] = console i's 2K RAM. */
int mt_ram(mt_batch* b, uint8_t* out);
/* out[i] = hash of console i's registers, RAM and cartridge RAM. */
int mt_hash(mt_batch* b, uint64_t* out);
/* out[i] = 1 if console i read a controller during its last frame (0 = lag frame). */
int mt_polled(mt_batch* b, uint8_t* out);

/* Console i becomes a copy of what console src[i] was before the call. */
int mt_gather(mt_batch* b, const int32_t* src);
/* Every console becomes a copy of console `index`. */
int mt_broadcast(mt_batch* b, int index);

/* Save / restore one console (mt_state_size bytes). */
int mt_save(mt_batch* b, int index, uint8_t* out);
int mt_load(mt_batch* b, int index, const uint8_t* in);
/* Save / restore all consoles (n * mt_state_size bytes). */
int mt_save_all(mt_batch* b, uint8_t* out);
int mt_load_all(mt_batch* b, const uint8_t* in);

/* Run console `index` one frame with `pad` and write its picture as
 * 256x240 RGB (3 bytes per pixel). If advance is 0 the console is left
 * untouched (the frame is run on a copy). */
int mt_render(mt_batch* b, int index, uint32_t pad, uint8_t* rgb, int advance);

#ifdef __cplusplus
}
#endif

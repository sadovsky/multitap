// Interface between the API layer and the GPU backend (host only).
#pragma once
#include "cart.h"

bool gpu_available();
const char* gpu_last_error();
void* gpu_new(Rom* rom, int n);
void gpu_free(void* g);
void gpu_rom_free(Rom* rom);
bool gpu_upload(void* g, int first, int count, const State* st, const u8* pram, const u8* cram);
bool gpu_download(void* g, int first, int count, State* st, u8* pram, u8* cram);
bool gpu_step(void* g, const u32* pads, int frames);
bool gpu_peek(void* g, const u16* addrs, int count, u8* out);
bool gpu_ram(void* g, u8* out);
bool gpu_hash(void* g, u64* out);
bool gpu_polled(void* g, u8* out);
bool gpu_gather(void* g, const i32* src);
bool gpu_broadcast(void* g, int index);

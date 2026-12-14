// iNES loading (host only).
#pragma once
#include <string>
#include <vector>
#include "mt.h"

struct Rom {
    CartInfo ci;
    std::vector<u8> prg, chr;
    std::string name;
    // Device copies, owned by the GPU backend.
    void* d_prg = nullptr;
    void* d_chr = nullptr;
};

u32 mt_crc32(const u8* data, size_t len);
// Returns an empty string on success, else the reason.
std::string rom_parse(Rom& rom, const u8* data, size_t len, const std::string& name);
std::string rom_load(Rom& rom, const std::string& path);
bool mapper_supported(u16 id);

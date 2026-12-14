#include "cart.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>

struct Fix {
    u32 crc;
    int mapper;
    char mirror;
    int prg_ram_kb;
    const char* patch;
};
// Corrections for ROM dumps with a wrong header, looked up by CRC-32. The
// list is optional and not part of the repository: put a src/fixes.inc beside
// this file, one line per dump:
//   {0x12345678, mapper (-1 keep), mirroring 'h'/'v'/'4' ('-' keep), PRG RAM KB (0 keep), "offset:hexbytes,..."},
static const Fix FIXES[] = {
#if __has_include("fixes.inc")
#include "fixes.inc"
#endif
    {0, -1, '-', 0, ""},
};

u32 mt_crc32(const u8* data, size_t len) {
    static u32 table[256];
    static bool ready = false;
    if (!ready) {
        for (u32 i = 0; i < 256; i++) {
            u32 c = i;
            for (int k = 0; k < 8; k++) c = (c & 1) ? 0xEDB88320u ^ (c >> 1) : c >> 1;
            table[i] = c;
        }
        ready = true;
    }
    u32 c = ~0u;
    for (size_t i = 0; i < len; i++) c = table[(c ^ data[i]) & 0xFF] ^ (c >> 8);
    return ~c;
}

bool mapper_supported(u16 id) {
    static const u16 ok[] = {0, 1, 2, 3, 4, 5, 7, 8, 9, 11, 13, 34, 41, 47, 64, 66, 68, 69, 71, 79,
                             105, 113, 118, 119, 144, 158, 206, 228, 232, 234, 241};
    for (u16 m : ok)
        if (m == id) return true;
    return false;
}

std::string rom_parse(Rom& rom, const u8* data, size_t len, const std::string& name) {
    if (len < 16 || memcmp(data, "NES\x1a", 4) != 0) return name + ": not an iNES file";
    const u8* h = data;
    bool nes2 = (h[7] & 0x0C) == 0x08;
    u32 mapper = (h[6] >> 4) | (h[7] & 0xF0);
    u32 submapper = 0;
    size_t prg_len = (size_t)h[4] * 0x4000, chr_len = (size_t)h[5] * 0x2000;
    u32 prg_ram = 0x2000, chr_ram = chr_len == 0 ? 0x2000 : 0;
    if (nes2) {
        mapper |= (h[8] & 0x0F) << 8;
        submapper = h[8] >> 4;
        prg_len |= (size_t)(h[9] & 0x0F) << 22;
        chr_len |= (size_t)(h[9] >> 4) << 21;
        auto sh = [](u8 v) -> u32 { return v ? 64u << v : 0; };
        prg_ram = sh(h[10] & 0x0F) + sh(h[10] >> 4);
        chr_ram = sh(h[11] & 0x0F) + sh(h[11] >> 4);
        if (chr_len == 0 && chr_ram == 0) chr_ram = 0x2000;
    } else {
        bool junk = false;
        for (int i = 12; i < 16; i++) junk |= h[i] != 0;
        // "DiskDude!" and similar text in the old header: the high mapper nibble is garbage.
        if (junk) mapper &= 0x0F;
    }
    size_t off = 16 + ((h[6] & 4) ? 512 : 0);
    if (prg_len == 0) return name + ": no PRG ROM";
    if (len < off + prg_len) return name + ": file is shorter than its header says";
    rom.prg.assign(data + off, data + off + prg_len);
    size_t chr_have = len - off - prg_len < chr_len ? len - off - prg_len : chr_len;
    rom.chr.assign(data + off + prg_len, data + off + prg_len + chr_have);
    rom.chr.resize(chr_len, 0);
    int mirror = (h[6] & 8) ? MIRROR_4 : (h[6] & 1) ? MIRROR_V : MIRROR_H;

    std::vector<u8> both(rom.prg);
    both.insert(both.end(), rom.chr.begin(), rom.chr.end());
    u32 crc = mt_crc32(both.data(), both.size());

    for (const Fix& f : FIXES) {
        if (f.crc != crc) continue;
        if (f.mapper >= 0) mapper = f.mapper;
        if (f.mirror == 'v') mirror = MIRROR_V;
        if (f.mirror == 'h') mirror = MIRROR_H;
        if (f.mirror == '4') mirror = MIRROR_4;
        if (f.prg_ram_kb) prg_ram = f.prg_ram_kb * 1024;
        // Patches repair damaged dumps: "offset:hexbytes,..." into PRG+CHR.
        const char* p = f.patch;
        while (*p) {
            char* end;
            size_t o = strtoul(p, &end, 16);
            p = end + 1;
            while (*p && *p != ',') {
                char b[3] = {p[0], p[1], 0};
                u8 v = (u8)strtoul(b, nullptr, 16);
                if (o < rom.prg.size()) rom.prg[o] = v;
                else if (o - rom.prg.size() < rom.chr.size()) rom.chr[o - rom.prg.size()] = v;
                o++;
                p += 2;
            }
            if (*p == ',') p++;
        }
    }

    // Board defaults the old header cannot express.
    if (mapper == 5 && prg_ram < 0x10000) prg_ram = 0x10000;
    if (mapper == 13) chr_ram = 0x4000;
    if (mapper == 119) chr_ram = 0x2000;
    if (prg_ram == 0) prg_ram = 0x2000;
    prg_ram = (prg_ram + 0x1FFF) & ~0x1FFFu;
    // Pad to whole 8K pages so banking math stays simple.
    rom.prg.resize((rom.prg.size() + 0x1FFF) & ~(size_t)0x1FFF, 0xFF);
    if (!rom.chr.empty()) rom.chr.resize((rom.chr.size() + 0x1FFF) & ~(size_t)0x1FFF, 0);

    CartInfo& c = rom.ci;
    memset(&c, 0, sizeof c);
    c.prg_size = (u32)rom.prg.size();
    c.chr_size = (u32)rom.chr.size();
    c.prg_ram_size = prg_ram;
    c.chr_ram_size = chr_ram;
    c.crc = crc;
    c.mapper = (u16)mapper;
    c.submapper = (u8)submapper;
    c.mirror = (u8)mirror;
    c.battery = (h[6] & 2) != 0;
    rom.name = name;
    if (!mapper_supported(c.mapper)) return name + ": mapper " + std::to_string(mapper) + " is not supported";
    return "";
}

std::string rom_load(Rom& rom, const std::string& path) {
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) return path + ": cannot open";
    std::vector<u8> data;
    u8 buf[65536];
    size_t n;
    while ((n = fread(buf, 1, sizeof buf, f)) > 0) data.insert(data.end(), buf, buf + n);
    fclose(f);
    size_t slash = path.find_last_of('/');
    return rom_parse(rom, data.data(), data.size(), slash == std::string::npos ? path : path.substr(slash + 1));
}

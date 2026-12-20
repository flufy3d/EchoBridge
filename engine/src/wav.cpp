#include "wav.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>

namespace eb {

void float_to_s16(const float * in, size_t n, int16_t * out) {
    for (size_t i = 0; i < n; i++) {
        out[i] = (int16_t) std::lround(std::clamp(in[i], -1.0f, 1.0f) * 32767.0f);
    }
}

bool write_wav16(const std::string & path, const std::vector<float> & pcm, int sample_rate) {
    FILE * f = fopen(path.c_str(), "wb");
    if (!f) {
        return false;
    }
    std::vector<int16_t> s(pcm.size());
    float_to_s16(pcm.data(), pcm.size(), s.data());
    const uint32_t data_sz = (uint32_t) (s.size() * 2);
    const uint32_t riff_sz = 36 + data_sz, fmt_sz = 16, rate = (uint32_t) sample_rate, byte_rate = rate * 2;
    const uint16_t fmt = 1, ch = 1, align = 2, bits = 16;
    fwrite("RIFF", 1, 4, f); fwrite(&riff_sz, 4, 1, f); fwrite("WAVE", 1, 4, f);
    fwrite("fmt ", 1, 4, f); fwrite(&fmt_sz, 4, 1, f);
    fwrite(&fmt, 2, 1, f); fwrite(&ch, 2, 1, f); fwrite(&rate, 4, 1, f);
    fwrite(&byte_rate, 4, 1, f); fwrite(&align, 2, 1, f); fwrite(&bits, 2, 1, f);
    fwrite("data", 1, 4, f); fwrite(&data_sz, 4, 1, f);
    fwrite(s.data(), 2, s.size(), f);
    return fclose(f) == 0;
}

bool read_wav16_mono(const std::string & path, std::vector<float> & out, int * sr) {
    FILE * f = fopen(path.c_str(), "rb");
    if (!f) {
        fprintf(stderr, "wav: cannot open %s\n", path.c_str());
        return false;
    }
    char riff[12];
    bool ok = fread(riff, 1, 12, f) == 12 && memcmp(riff, "RIFF", 4) == 0 && memcmp(riff + 8, "WAVE", 4) == 0;
    uint16_t fmt = 0, ch = 0, bits = 0;
    uint32_t rate = 0;
    bool have_fmt = false, have_data = false;
    // walk the chunks: LIST/fact chunks may sit between fmt and data
    while (ok && !have_data) {
        char id[4];
        uint32_t sz = 0;
        if (fread(id, 1, 4, f) != 4 || fread(&sz, 4, 1, f) != 1) {
            ok = false;
            break;
        }
        if (memcmp(id, "fmt ", 4) == 0 && sz >= 16) {
            uint8_t b[16];
            ok = fread(b, 1, 16, f) == 16 && fseek(f, (long) (sz - 16 + (sz & 1)), SEEK_CUR) == 0;
            memcpy(&fmt, b, 2); memcpy(&ch, b + 2, 2); memcpy(&rate, b + 4, 4); memcpy(&bits, b + 14, 2);
            have_fmt = true;
        } else if (memcmp(id, "data", 4) == 0) {
            if (!have_fmt || fmt != 1 || ch != 1 || bits != 16 || rate != 16000) {
                fprintf(stderr, "wav: %s is not 16-bit PCM mono 16 kHz (fmt %u, %u ch, %u bit, %u Hz)\n",
                        path.c_str(), fmt, ch, bits, rate);
                ok = false;
                break;
            }
            std::vector<int16_t> s(sz / 2);
            const size_t n = fread(s.data(), 2, s.size(), f);
            out.resize(n);
            for (size_t i = 0; i < n; i++) {
                out[i] = (float) s[i] / 32768.0f;
            }
            have_data = true;
        } else {
            ok = fseek(f, (long) (sz + (sz & 1)), SEEK_CUR) == 0;
        }
    }
    fclose(f);
    if (sr) {
        *sr = (int) rate;
    }
    if (!ok || !have_data) {
        fprintf(stderr, "wav: cannot read %s\n", path.c_str());
        return false;
    }
    return true;
}

}  // namespace eb

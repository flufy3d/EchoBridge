#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace eb {

// mono float [-1, 1] -> 16-bit PCM WAV
bool write_wav16(const std::string & path, const std::vector<float> & pcm, int sample_rate);

// mono float [-1, 1] -> little-endian int16
void float_to_s16(const float * in, size_t n, int16_t * out);

// 16-bit PCM mono 16 kHz WAV -> float, int16 / 32768 like soundfile (the ASR references read it that way).
// Anything else is rejected rather than resampled; *sr gets the file's rate.
bool read_wav16_mono(const std::string & path, std::vector<float> & out, int * sr = nullptr);

}  // namespace eb

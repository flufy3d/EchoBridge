// TTS benchmark and parity/soak tool for the llama.cpp Qwen3-TTS engine.
//
// Bench (same texts and metrics as scripts/bench_tts_vllm.py, no playback):
//   echobridge-tts-bench --talker T.gguf --mmproj M.gguf --voice-wav ref.wav --voice-text ref.txt [--repeat 3]
//   (or --voice-file V.json, a stored voice; --save-voice V.json writes the encoded clip)
// Parity (greedy codes, one JSON line per text):  --greedy --codes-out codes.jsonl --text "..."
// Soak (continuous stream for N seconds):          --soak 600 --out-dir DIR
// Cancel latency:                                   --cancel-after 10

#include "bench_util.h"
#include "tts.h"
#include "wav.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

using eb::median;
using eb::pct;
using eb::playout;
using eb::Playout;

namespace {

const std::vector<std::string> kTexts = {
    "你好呀，我在呢。",
    "今天也要开开心心的呀。",
    "现在是晚上十一点，该准备休息啦。",
    "我看看哦，这个大概是一个蓝色的杯子。",
    "23 乘以 47 等于 1081。",
};

const std::vector<std::string> kSoakTexts = {
    "今天天气不错，我们可以一起去公园散散步，看看湖边的柳树，再找个长椅坐下来聊聊天。",
    "如果你累了，就先休息一会儿吧，喝点温水，听听喜欢的歌，等精神好一些我们再继续。",
    "我刚刚想到一个有趣的问题：为什么天空是蓝色的？其实是因为阳光里的蓝光更容易被空气散射。",
    "晚上十一点了，明天还要早起，记得把闹钟定好，手机放远一点，早点睡觉才有精神。",
    "二零二六年十二月十八日，星期五，北京晴，最高气温三度，最低气温零下七度，注意保暖。",
};

std::string read_file(const std::string & path) {
    std::ifstream f(path);
    std::stringstream ss;
    ss << f.rdbuf();
    std::string s = ss.str();
    while (!s.empty() && (s.back() == '\n' || s.back() == '\r' || s.back() == ' ')) s.pop_back();
    return s;
}

std::string json_escape(const std::string & s) {
    std::string o;
    for (char c : s) {
        if (c == '"' || c == '\\') { o += '\\'; o += c; }
        else if (c == '\n') o += "\\n";
        else o += c;
    }
    return o;
}

void usage() {
    fprintf(stderr,
        "usage: echobridge-tts-bench --talker T.gguf --mmproj M.gguf (--voice-wav W --voice-text TXT | --voice-file V.json)\n"
        "  [--save-voice V.json]\n"
        "  [--text S]... [--repeat N] [--seed N] [--greedy] [--codes-out F] [--out-dir D]\n"
        "  [--soak SECONDS] [--cancel-after FRAMES] [--threads N] [--temp F] [--no-warmup]\n");
}

}  // namespace

int main(int argc, char ** argv) {
    eb::TtsParams params;
    std::string voice_wav, voice_text_file, voice_file, save_voice, codes_out, out_dir;
    std::vector<std::string> texts;
    int repeat = 3, soak_s = 0, cancel_after = 0;
    uint32_t seed = 1234;
    bool greedy = false, warmup = true;

    for (int i = 1; i < argc; i++) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) { usage(); exit(1); }
            return argv[++i];
        };
        if (a == "--talker") params.talker_path = next();
        else if (a == "--mmproj") params.mmproj_path = next();
        else if (a == "--voice-wav") voice_wav = next();
        else if (a == "--voice-text") voice_text_file = next();
        else if (a == "--voice-file") voice_file = next();
        else if (a == "--save-voice") save_voice = next();
        else if (a == "--text") texts.push_back(next());
        else if (a == "--repeat") repeat = std::stoi(next());
        else if (a == "--seed") seed = (uint32_t) std::stoul(next());
        else if (a == "--greedy") greedy = true;
        else if (a == "--codes-out") codes_out = next();
        else if (a == "--out-dir") out_dir = next();
        else if (a == "--soak") soak_s = std::stoi(next());
        else if (a == "--cancel-after") cancel_after = std::stoi(next());
        else if (a == "--threads") params.n_threads = std::stoi(next());
        else if (a == "--temp") params.temp = std::stof(next());
        else if (a == "--no-warmup") warmup = false;
        else { usage(); return 1; }
    }
    if (params.talker_path.empty() || params.mmproj_path.empty() ||
        (voice_file.empty() && (voice_wav.empty() || voice_text_file.empty()))) {
        usage();
        return 1;
    }
    if (texts.empty()) texts = kTexts;

    const auto t_load = std::chrono::steady_clock::now();
    eb::Tts tts;
    if (!tts.load(params)) return 1;
    eb::TtsVoice voice;
    if (!voice_file.empty()) {
        if (!eb::load_voice_file(voice_file, voice)) return 1;
    } else {
        const auto t_enc = std::chrono::steady_clock::now();
        if (!tts.encode_voice("voice", voice_wav, read_file(voice_text_file), voice)) return 1;
        printf("{\"encode_voice_ms\":%.1f,\"ref_frames\":%zu}\n",
               std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_enc).count(),
               voice.ref_codes.size() / voice.n_codebooks);
        if (!save_voice.empty() && !eb::save_voice_file(save_voice, voice)) return 1;
    }
    voice.id = "voice";
    if (!tts.add_voice(voice)) return 1;
    const double load_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_load).count();
    const int sr = tts.sample_rate();

    // first synthesis encodes the voice and allocates the graphs; reported, not counted
    if (warmup) {
        eb::TtsStats st;
        const auto tw = std::chrono::steady_clock::now();
        if (!tts.synthesize("你好。", "voice", [](const float *, size_t) {}, &st, nullptr, seed)) return 1;
        const double warm_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tw).count();
        printf("{\"load_ms\":%.1f,\"warmup_ms\":%.1f}\n", load_ms, warm_ms);
        fflush(stdout);
    }

    if (cancel_after > 0) {
        // cancel latency: flag set after N frames -> synthesize() returns, no audio after the flag
        // a watcher thread raises the flag once cancel_after frames of audio are out, like a barge-in
        std::vector<double> lat;
        for (int r = 0; r < repeat; r++) {
            std::atomic<bool> cancel{false}, done{false};
            std::atomic<int64_t> samples_out{0};
            std::chrono::steady_clock::time_point t_cancel{};
            size_t after = 0;
            eb::TtsStats st;
            std::thread watcher([&] {
                while (!done.load()) {
                    if (!cancel.load() && samples_out.load() >= (int64_t) cancel_after * 1920) {
                        t_cancel = std::chrono::steady_clock::now();
                        cancel = true;
                    }
                    std::this_thread::sleep_for(std::chrono::microseconds(100));
                }
            });
            const bool ok = tts.synthesize(kSoakTexts[0], "voice", [&](const float *, size_t n) {
                if (cancel.load()) after += n;
                samples_out += (int64_t) n;
            }, &st, &cancel, seed + (uint32_t) r);
            const auto t_end = std::chrono::steady_clock::now();
            done = true;
            watcher.join();
            if (!ok) return 1;
            const double ms = st.cancelled ? std::chrono::duration<double, std::milli>(t_end - t_cancel).count() : -1.0;
            if (st.cancelled) lat.push_back(ms);
            printf("{\"cancel_ms\":%.2f,\"frames\":%d,\"samples_after_cancel\":%zu,\"cancelled\":%s}\n",
                   ms, st.frames, after, st.cancelled ? "true" : "false");
            fflush(stdout);
        }
        printf("{\"cancel_ms_p50\":%.2f,\"cancel_ms_max\":%.2f}\n", median(lat), pct(lat, 1.0));
        return 0;
    }

    if (soak_s > 0) {
        // continuous stream: texts back to back, every chunk boundary recorded
        std::vector<float> all;
        std::vector<size_t> bounds;
        std::vector<double> rtfs, firsts;
        double stall_total = 0;
        const auto t_start = std::chrono::steady_clock::now();
        int n = 0;
        while (std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count() < soak_s) {
            const std::string & text = kSoakTexts[(size_t) n % kSoakTexts.size()];
            eb::TtsStats st;
            std::vector<std::pair<double, size_t>> arrivals;
            const auto t0 = std::chrono::steady_clock::now();
            if (!tts.synthesize(text, "voice", [&](const float * pcm, size_t k) {
                    arrivals.push_back({std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(), k});
                    bounds.push_back(all.size());
                    all.insert(all.end(), pcm, pcm + k);
                }, &st, nullptr, seed + (uint32_t) n)) {
                return 1;
            }
            const Playout pl = playout(arrivals, sr);
            stall_total += pl.stall_ms;
            rtfs.push_back(st.total_ms / std::max(1.0, 1000.0 * (double) st.samples / sr));
            firsts.push_back(st.first_chunk_ms);
            printf("{\"i\":%d,\"frames\":%d,\"eos\":%s,\"first_chunk_ms\":%.1f,\"rtf\":%.3f,\"stall_ms\":%.1f,\"elapsed_s\":%.1f}\n",
                   n, st.frames, st.eos ? "true" : "false", st.first_chunk_ms, rtfs.back(), pl.stall_ms,
                   std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count());
            fflush(stdout);
            n++;
        }
        if (!out_dir.empty()) {
            eb::write_wav16(out_dir + "/soak.wav", all, sr);
            FILE * f = fopen((out_dir + "/soak_bounds.txt").c_str(), "w");
            for (size_t b : bounds) fprintf(f, "%zu\n", b);
            fclose(f);
        }
        printf("{\"soak_utterances\":%d,\"audio_s\":%.1f,\"first_chunk_ms_p50\":%.1f,\"rtf_p50\":%.3f,\"rtf_max\":%.3f,\"stall_ms_total\":%.1f}\n",
               n, (double) all.size() / sr, median(firsts), median(rtfs), pct(rtfs, 1.0), stall_total);
        return 0;
    }

    FILE * codes_f = codes_out.empty() ? nullptr : fopen(codes_out.c_str(), "w");
    std::vector<double> all_first, all_rtf;
    for (size_t ti = 0; ti < texts.size(); ti++) {
        const std::string & text = texts[ti];
        std::vector<double> firsts, totals, rtfs, gaps, stalls, prefills, frame_p50, frame_p95, chunk0;
        double audio_s = 0, first_audio_ms = 0;
        int frames = 0;
        bool eos = true;
        for (int r = 0; r < repeat; r++) {
            eb::TtsStats st;
            std::vector<std::pair<double, size_t>> arrivals;
            std::vector<float> pcm_all;
            std::vector<int32_t> codes;
            const auto t0 = std::chrono::steady_clock::now();
            if (!tts.synthesize(text, "voice", [&](const float * pcm, size_t n) {
                    arrivals.push_back({std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(), n});
                    pcm_all.insert(pcm_all.end(), pcm, pcm + n);
                }, &st, nullptr, seed + (uint32_t) r, greedy, codes_f ? &codes : nullptr)) {
                return 1;
            }
            const Playout pl = playout(arrivals, sr);
            firsts.push_back(st.first_chunk_ms);
            totals.push_back(st.total_ms);
            audio_s = (double) st.samples / sr;
            rtfs.push_back(st.total_ms / std::max(1.0, audio_s * 1000.0));
            gaps.push_back(pl.gap_after_first_ms);
            stalls.push_back(pl.stall_ms);
            prefills.push_back(st.prefill_ms);
            std::vector<double> fm(st.frame_ms.begin(), st.frame_ms.end());
            frame_p50.push_back(median(fm));
            frame_p95.push_back(pct(fm, 0.95));
            chunk0.push_back(st.chunk_ms.empty() ? 0 : st.chunk_ms[0]);
            first_audio_ms = pl.first_audio_ms;
            frames = st.frames;
            eos = eos && st.eos;
            std::string wav_path;
            if (!out_dir.empty()) {
                wav_path = out_dir + "/t" + std::to_string(ti) + "_r" + std::to_string(r) + ".wav";
                eb::write_wav16(wav_path, pcm_all, sr);
            }
            if (codes_f) {
                fprintf(codes_f, "{\"text\":\"%s\",\"repeat\":%d,\"greedy\":%s,\"wav\":\"%s\",\"codes\":[",
                        json_escape(text).c_str(), r, greedy ? "true" : "false", json_escape(wav_path).c_str());
                for (size_t k = 0; k < codes.size(); k++) fprintf(codes_f, "%s%d", k ? "," : "", codes[k]);
                fprintf(codes_f, "]}\n");
            }
        }
        all_first.insert(all_first.end(), firsts.begin(), firsts.end());
        all_rtf.insert(all_rtf.end(), rtfs.begin(), rtfs.end());
        printf("{\"text\":\"%s\",\"audio_s\":%.2f,\"frames\":%d,\"eos\":%s,"
               "\"first_chunk_ms_p50\":%.1f,\"first_chunk_ms_max\":%.1f,\"first_chunk_audio_ms\":%.1f,"
               "\"gap_after_first_ms_max\":%.1f,\"stall_ms_max\":%.1f,\"rtf_p50\":%.3f,"
               "\"prefill_ms_p50\":%.1f,\"frame_ms_p50\":%.2f,\"frame_ms_p95\":%.2f,\"first_code2wav_ms_p50\":%.2f}\n",
               json_escape(text).c_str(), audio_s, frames, eos ? "true" : "false",
               median(firsts), pct(firsts, 1.0), first_audio_ms, pct(gaps, 1.0), pct(stalls, 1.0),
               median(totals) / std::max(1.0, audio_s * 1000.0),
               median(prefills), median(frame_p50), median(frame_p95), median(chunk0));
        fflush(stdout);
    }
    if (codes_f) fclose(codes_f);
    printf("{\"all_first_chunk_ms_p50\":%.1f,\"all_first_chunk_ms_max\":%.1f,\"all_rtf_p50\":%.3f,\"all_rtf_max\":%.3f}\n",
           median(all_first), pct(all_first, 1.0), median(all_rtf), pct(all_rtf, 1.0));
    return 0;
}

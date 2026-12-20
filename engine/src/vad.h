#pragma once

// Silero VAD on the CPU, and the per-session segmenter (phase 3 plan §4.6; port of
// src/echobridge/vad.py:136-436, SileroVAD).  The network runs as plain C++ loops in float64 (plan R3: the
// F32 ggml graph reached |Δp| 1.03e-5 on V1; see vad.cpp's header comment).
//
// Owner: the "vad" module agent.  Weights: scripts/silero_vad_to_gguf.py writes silero-vad 6.2.3's JIT
// state_dict (16 kHz tensors only) as F32 GGUF (~/models/echobridge/silero-vad-6.2.3-f32.gguf).
// Gates (§6.2): V1 per-window |Δp| ≤ 1e-5 against ONNX; V2 identical events against Python SileroVAD.
//
// Threads: SileroNet is loaded once by the loader thread and is read-only afterwards; prob() is safe
// from any number of threads at once as long as each passes its own SileroState.  Vad is owned by one
// Session and is called only under Session::mu (the reader thread, and reset() from close/cancel on
// other threads); it has no lock of its own.  Nothing here blocks or touches the GPU.

#include "config.h"

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace eb {

// Per-caller recurrent state of one SileroNet user (§4.6.2): LSTM h/c (128 each, float64) and the
// 64-sample context carried between windows, on the host (≈ 2.3 KB; prob() works on its own stack, ≈ 30 KB).
// Move-only; a moved-from state is usable again after reset().  reset() = silero reset_states
// (h = c = ctx = 0).
class SileroState {
public:
    SileroState();
    ~SileroState();
    SileroState(SileroState &&) noexcept;
    SileroState & operator=(SileroState &&) noexcept;
    SileroState(const SileroState &) = delete;
    SileroState & operator=(const SileroState &) = delete;

    void reset();

    struct Impl;
    Impl * impl() const { return impl_.get(); }

private:
    std::unique_ptr<Impl> impl_;
};

// The read-only Silero 16 kHz network (§4.6.2): concat(ctx64, x512) -> right reflect pad 64 -> STFT conv
// (258x256, stride 128) -> magnitude -> 4 x (conv1d k=3 pad=1 + bias + ReLU; strides 1,2,2,1) ->
// LSTMCell(128) (i,f,g,o) -> ReLU -> 1x1 conv -> sigmoid.  F32 weights from the GGUF, computed in float64
// with plain loops on the calling thread (R3; nothing below F32, no F16 im2col, no ggml_conv_1d).  No VRAM,
// one thread per prob() call, as silero-vad's ONNX session runs intra_op/inter_op 1 (utils_vad.py:70-71).
class SileroNet {
public:
    static constexpr int kWindow = 512;   // samples per window (32 ms at 16 kHz)
    static constexpr int kContext = 64;   // carried samples
    static constexpr int kHidden = 128;

    SileroNet();
    ~SileroNet();
    SileroNet(const SileroNet &) = delete;
    SileroNet & operator=(const SileroNet &) = delete;

    // Loader thread, once: reads the GGUF (1.2 MB) and keeps float64 copies of the weights (≈ 2.4 MB).
    // false + log on failure (the loader then reports workers.vad failed).  Blocks on file I/O (< 10 ms est.).
    bool load(const std::string & gguf_path);
    bool loaded() const;

    // One window: x = kWindow samples, int16 / 32768.  Updates st (h, c, ctx) and returns the speech
    // probability.  Any thread; no locks (st is the caller's).  CPU ≈ 0.19 ms median, p99 0.34-0.52 ms
    // (measured, i7-5820K, var/bench/phase9/p3_vad/REPORT.md).
    float prob(const float * x, SileroState & st) const;

    struct Impl;

private:
    std::unique_ptr<Impl> impl_;
};

// The VAD settings (§4.1.2, §1 Silero bullet).  Defaults = config.py code defaults (min speech 200;
// the deployment env file sets 250).  The session and echobridge-gateway-tool both build theirs with
// from(Settings), so config.h is the one source of defaults; the initializers below mirror it, and
// `--vad-events --print-params` reports whether they still agree (struct_defaults_equal).
struct VadParams {
    int endpoint_ms = 500;
    int min_speech_ms = 200;
    int max_speech_ms = 15000;
    int pre_roll_ms = 800;
    int playback_pre_roll_ms = 300;
    int long_pre_roll_ms = 300;
    int long_pre_roll_after_ms = 2500;
    int tail_pad_ms = 100;
    int speculative_lead_ms = 150;
    int speculative_long_lead_ms = 350;
    int speculative_long_after_ms = 2500;
    int start_ms = 64;
    int start_gap_windows = 1;
    int short_carry_ms = 1000;
    double threshold = 0.5;        // SILERO_THRESHOLD
    double start_threshold = 0.35; // SILERO_START_THRESHOLD (min'ed with threshold, vad.py:149-151)

    // copies the Settings fields of the same names (reads data only; no config.cpp call)
    static VadParams from(const Settings & s);
};

// vad.py VADEvent, minus "delta" (dead in Py, §4.7.1).
struct VadEvent {
    enum class Kind { Started, Early, Resume, Final };
    Kind kind = Kind::Started;
    std::string item_id;   // "item_<n>", n counted per Vad (CHG: Py's are global, unfrozen)
    int speech_ms = 0;     // Early, Resume, Final
    std::string pcm;       // Early, Final: mono 16 kHz s16le bytes, exactly vad.py's bytes (may be odd
                           // length when pushes were odd; the session hands pcm.size()/2 samples to ASR)
};

// vad.py SileroVAD, rule for rule (§4.6.3): 512-sample windows cut from a byte buffer; start threshold
// min(thr, start_thr) idle / thr in playback; start_windows x 32 ≥ start_ms with start_gap_windows of
// tolerance; hysteresis (the opening threshold judges the segment); pre-roll = Py's deque of the last
// max(1, max(pre, playback_pre) / 20) pushes, cut by _pre_roll_pcm; early once at speech ≥ min and
// silence ≥ endpoint − lead (lead 150, or 350 after 2.5 s); resume when speech returns after an early;
// final at silence ≥ endpoint or speech ≥ max, the rest of that push discarded (vad.py:389-391); trim
// max(0, silence − tail_pad) with the long-pre-roll trim keeping the carry in front; short carry only
// outside playback, aged by len/32 per idle push, expires when > short_carry_ms.  Early and final PCM
// come from the same trim function (byte-identical without a resume; AsrStream relies on it).
class Vad {
public:
    // net: loaded, outlives the Vad
    Vad(const SileroNet & net, const VadParams & p);
    ~Vad();
    Vad(const Vad &) = delete;
    Vad & operator=(const Vad &) = delete;

    // One input_audio_buffer.append payload (decoded bytes).  Returns the events in order.  Empty input
    // -> no events.  Called under Session::mu (reader thread).  CPU only: one SileroNet::prob per completed
    // 512-sample window, ≈ 0.19 ms median, p99 0.34-0.52 ms each (measured; see prob()).
    std::vector<VadEvent> push(const std::string & pcm_bytes);

    // The open segment's bytes so far (carry + pre-roll + windows), for AsrStream::audio (§4.7.2);
    // empty when idle.  Valid until the next push()/reset().
    const std::string & segment() const;
    // vad.py active: a segment is open
    bool active() const;
    // vad.py reset: drops the open segment, pre-roll, window tail, carry, and resets the Silero state.
    // Does not reset item numbering.  (The session calls AsrStream::cancel() too when it dropped an open
    // segment, §4.6.4.)
    void reset();
    // vad.py set_playback: thresholds and pre-roll of "a response is playing"
    void set_playback(bool playing);

    const VadParams & params() const { return p_; }

private:
    const SileroNet & net_;
    VadParams p_;
    SileroState st_;
    struct State;
    std::unique_ptr<State> s_;  // the port's private state (vad.cpp)
};

// Whether a listener's VAD hears a rendering (s16 24 kHz mono) as one utterance; the gateway runs it on every
// greeting rendering before it pins it (var/bench/phase9/p3_tts_greeting/REPORT.md).  The PCM is taken to 16 kHz
// (linear, as tests/blackbox/test_response.py pcm24k_to_16k), pauses longer than 200 ms (20 ms frames under 2 % of
// the loudest frame's RMS) are cut to 200 ms (squeeze_pauses: the check is about whether every clause is speech to
// the VAD, not about where the clause pauses fall), 900 ms of silence are appended, and the result is pushed in
// 20 ms pieces through a fresh Vad(net, p).  ok: exactly one final, with speech_ms >= p.min_speech_ms, and it
// ends at most cover_ms before the end of the speech energy (the last 20 ms frame with RMS >= 5 % of the loudest),
// i.e. the last clause is inside the segment.  CPU only, ≈ 15-30 ms for a 2 s greeting.
struct UtteranceCheck {
    bool ok = false;
    int finals = 0;          // VAD finals, short ones included
    int completed = 0;       // finals with speech_ms >= min_speech_ms
    int speech_end_ms = 0;   // end of the speech energy (squeezed 16 kHz time)
    int seg_end_ms = 0;      // end of the first completed segment's audio (same time base), 0 without one
    std::string why;         // empty when ok
};
UtteranceCheck check_one_utterance(const SileroNet & net, const VadParams & p, const int16_t * pcm24, size_t n,
                                   int cover_ms = 150);

}  // namespace eb

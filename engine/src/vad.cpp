// Silero VAD in plain C++ loops, and the per-session segmenter (phase 3 plan §4.6; contract in vad.h).
//
// SileroNet/SileroState: silero-vad 6.2.3's 16 kHz network, weights from scripts/silero_vad_to_gguf.py (the JIT
// state_dict, F32 in the GGUF).  One window = OnnxWrapper.__call__ (silero_vad/utils_vad.py): cat(context64,
// x512), run, context = the last 64 input samples.  Gate V1 (§6.2): |dp| <= 1e-5 per window against
// silero_vad.onnx.
//
// Why loops and float64, not the plan's ggml graph (R3): the F32 ggml graph (F32 im2col + mul_mat, 1 thread;
// var/bench/phase9/p3_vad/work/vad_ggml_graph.cpp) reached max |dp| 1.03e-5 on V1 (phase5_question_16k.wav,
// offset 21 ms, window 59).  ONNX itself is up to 6.9e-6 off the exact (float64) result on the same set, and any
// F32 implementation adds its own rounding of similar size in either direction.  Accumulating in float64 removes
// ours, so |dp| is bounded by ONNX's own error.  The weights stay F32 in the file; nothing is computed in less than
// F32 anywhere (no F16 im2col, no ggml_conv_1d).
//
// Vad: src/echobridge/vad.py SileroVAD (136-436) ported rule for rule; each rule cites its vad.py line.  Gate V2:
// identical events (kind, push index, speech_ms, PCM sha256) against Python on the same pushes.

#include "vad.h"

#include "ggml.h"
#include "gguf.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <deque>

namespace eb {

namespace {

constexpr int kWin = SileroNet::kWindow;    // 512 samples
constexpr int kCtx = SileroNet::kContext;   // 64
constexpr int kHid = SileroNet::kHidden;    // 128
constexpr int kIn = kCtx + kWin;            // 576: OnnxWrapper's torch.cat([self._context, x])
constexpr int kPad = 64;                    // the STFT module's ReflectionPad1d((0, 64)), right side only
constexpr int kStftIn = kIn + kPad;         // 640
constexpr int kFilter = 256;                // STFT basis width
constexpr int kHop = 128;                   // STFT conv stride
constexpr int kFrames = (kStftIn - kFilter) / kHop + 1;  // 4
constexpr int kBins = kFilter / 2 + 1;      // 129: basis rows [0, 129) real, [129, 258) imaginary
constexpr int kGates = 4 * kHid;            // 512: LSTMCell i, f, g, o
constexpr int kMaxCh = 129;                 // widest activation (the magnitude)

// The 15 tensors of scripts/silero_vad_to_gguf.py, as ggml ne (the PyTorch shape reversed).
struct TensorSpec {
    const char * name;
    int64_t ne0, ne1, ne2;
};
const TensorSpec kTensors[] = {
    {"stft.forward_basis_buffer", 256, 1, 258},
    {"encoder.0.reparam_conv.weight", 3, 129, 128},
    {"encoder.0.reparam_conv.bias", 128, 1, 1},
    {"encoder.1.reparam_conv.weight", 3, 128, 64},
    {"encoder.1.reparam_conv.bias", 64, 1, 1},
    {"encoder.2.reparam_conv.weight", 3, 64, 64},
    {"encoder.2.reparam_conv.bias", 64, 1, 1},
    {"encoder.3.reparam_conv.weight", 3, 64, 128},
    {"encoder.3.reparam_conv.bias", 128, 1, 1},
    {"decoder.rnn.weight_ih", 128, 512, 1},
    {"decoder.rnn.weight_hh", 128, 512, 1},
    {"decoder.rnn.bias_ih", 512, 1, 1},
    {"decoder.rnn.bias_hh", 512, 1, 1},
    {"decoder.decoder.2.weight", 1, 128, 1},
    {"decoder.decoder.2.bias", 1, 1, 1},
};
constexpr int kNumTensors = (int) (sizeof kTensors / sizeof kTensors[0]);

// encoder.N.reparam_conv: torch.conv1d(x, w, b, stride, padding=1) with k=3 (the JIT code); strides 1, 2, 2, 1
constexpr int kEncStride[4] = {1, 2, 2, 1};
constexpr int kK = 3;

double sigmoid(double z) { return 1.0 / (1.0 + std::exp(-z)); }

// Python a // b (floor) for b > 0: vad.py:158-163 and :297 use // on ints, which only differ from C++ / for a
// negative (misconfigured) value; floor keeps even that identical.
long long py_floordiv(long long a, long long b) {
    long long q = a / b;
    if ((a % b) != 0 && ((a < 0) != (b < 0))) --q;
    return q;
}

// Python s[a:b] with None = omitted, for the byte slices of vad.py (negative and out-of-range indices clamp the
// way CPython's slice.indices does for step 1).
std::string py_slice(const std::string & s, const long long * a, const long long * b) {
    const long long n = (long long) s.size();
    auto norm = [n](long long i) {
        if (i < 0) {
            i += n;
            if (i < 0) i = 0;
        } else if (i > n) {
            i = n;
        }
        return i;
    };
    const long long lo = a ? norm(*a) : 0;
    const long long hi = b ? norm(*b) : n;
    return hi > lo ? s.substr((size_t) lo, (size_t) (hi - lo)) : std::string();
}
std::string py_head(const std::string & s, long long b) { return py_slice(s, nullptr, &b); }  // s[:b]
std::string py_tail(const std::string & s, long long a) { return py_slice(s, &a, nullptr); }  // s[a:]

}  // namespace

// ---- SileroNet ----------------------------------------------------------------------------------------------

// Every weight is held in float64 and transposed so that the innermost loop runs over output channels: each
// input value is added into a contiguous accumulator row (an axpy the compiler vectorizes without reassociating
// any sum, so the build stays deterministic and needs no -ffast-math).
struct SileroNet::Impl {
    std::vector<double> stft_t;   // [kFilter][2 * kBins]: stft_t[n][f] = basis[f][0][n]
    std::vector<double> enc_t[4]; // [Cin * 3][Cout]:     enc_t[ic * 3 + k][oc] = W[oc][ic][k]
    std::vector<double> enc_b[4]; // [Cout]
    int enc_cin[4] = {}, enc_cout[4] = {};
    std::vector<double> ih_t;     // [kHid][kGates]: ih_t[j][i] = W_ih[i][j]
    std::vector<double> hh_t;     // [kHid][kGates]
    std::vector<double> b_ih, b_hh;
    std::vector<double> out_w;    // [kHid]
    double out_b = 0;
};

struct SileroState::Impl {
    double h[kHid] = {};
    double c[kHid] = {};
    float ctx[kCtx] = {};  // the last 64 input samples (F32, as OnnxWrapper keeps them)
};

SileroState::SileroState() : impl_(new Impl) {}
SileroState::~SileroState() = default;
SileroState::SileroState(SileroState &&) noexcept = default;
SileroState & SileroState::operator=(SileroState &&) noexcept = default;

// OnnxWrapper.reset_states: state = 0 and context = empty, which the next call turns into 64 zeros.  A
// moved-from state gets a fresh Impl, so reset() makes it usable again.
void SileroState::reset() {
    if (!impl_) {
        impl_.reset(new Impl);
        return;
    }
    *impl_ = Impl{};
}

SileroNet::SileroNet() = default;
SileroNet::~SileroNet() = default;

bool SileroNet::load(const std::string & gguf_path) {
    ggml_context * ctx = nullptr;
    gguf_init_params gp = {false, &ctx};
    gguf_context * g = gguf_init_from_file(gguf_path.c_str(), gp);
    if (!g) {
        EB_LOGE("vad", "silero: cannot read GGUF %s", gguf_path.c_str());
        return false;
    }
    std::string arch;
    const int64_t ka = gguf_find_key(g, "general.architecture");
    if (ka >= 0 && gguf_get_kv_type(g, ka) == GGUF_TYPE_STRING) arch = gguf_get_val_str(g, ka);
    const int64_t n_tensors = gguf_get_n_tensors(g);
    gguf_free(g);  // the tensor data lives in ctx
    struct CtxFree {
        ggml_context * c;
        ~CtxFree() { if (c) ggml_free(c); }
    } ctx_free{ctx};  // freed once the weights are copied out

    if (arch != "silero-vad" || n_tensors != kNumTensors) {
        EB_LOGE("vad", "silero: %s is not the silero-vad GGUF (architecture \"%s\", %lld tensors, want %d)",
                gguf_path.c_str(), arch.c_str(), (long long) n_tensors, kNumTensors);
        return false;
    }
    const float * t[kNumTensors] = {};
    for (int i = 0; i < kNumTensors; i++) {
        const TensorSpec & s = kTensors[i];
        const ggml_tensor * x = ggml_get_tensor(ctx, s.name);
        if (!x || x->type != GGML_TYPE_F32 || x->ne[0] != s.ne0 || x->ne[1] != s.ne1 || x->ne[2] != s.ne2 ||
            x->ne[3] != 1 || !ggml_is_contiguous(x)) {
            EB_LOGE("vad", "silero: %s: tensor %s missing, not F32, or not [%lld, %lld, %lld]", gguf_path.c_str(),
                    s.name, (long long) s.ne0, (long long) s.ne1, (long long) s.ne2);
            return false;
        }
        t[i] = (const float *) x->data;  // row-major in the PyTorch shape
    }

    auto impl = std::make_unique<Impl>();
    impl->stft_t.resize((size_t) kFilter * 2 * kBins);
    for (int f = 0; f < 2 * kBins; f++) {
        for (int n = 0; n < kFilter; n++) impl->stft_t[(size_t) n * 2 * kBins + f] = t[0][(size_t) f * kFilter + n];
    }
    for (int e = 0; e < 4; e++) {
        const TensorSpec & s = kTensors[1 + 2 * e];
        const int cin = (int) s.ne1, cout = (int) s.ne2;
        impl->enc_cin[e] = cin;
        impl->enc_cout[e] = cout;
        impl->enc_t[e].resize((size_t) cin * kK * cout);
        for (int oc = 0; oc < cout; oc++) {
            for (int ic = 0; ic < cin; ic++) {
                for (int k = 0; k < kK; k++) {
                    impl->enc_t[e][((size_t) ic * kK + k) * cout + oc] = t[1 + 2 * e][((size_t) oc * cin + ic) * kK + k];
                }
            }
        }
        impl->enc_b[e].assign(t[2 + 2 * e], t[2 + 2 * e] + cout);
    }
    impl->ih_t.resize((size_t) kHid * kGates);
    impl->hh_t.resize((size_t) kHid * kGates);
    for (int i = 0; i < kGates; i++) {
        for (int j = 0; j < kHid; j++) {
            impl->ih_t[(size_t) j * kGates + i] = t[9][(size_t) i * kHid + j];
            impl->hh_t[(size_t) j * kGates + i] = t[10][(size_t) i * kHid + j];
        }
    }
    impl->b_ih.assign(t[11], t[11] + kGates);
    impl->b_hh.assign(t[12], t[12] + kGates);
    impl->out_w.assign(t[13], t[13] + kHid);
    impl->out_b = t[14][0];
    impl_ = std::move(impl);
    EB_LOGI("vad", "silero loaded: %s (%d tensors F32, computed in float64 on the calling thread)",
            gguf_path.c_str(), kNumTensors);
    return true;
}

bool SileroNet::loaded() const {
    return impl_ != nullptr;
}

// One window of the JIT model's _model.forward, every layer in the JIT's order (vad.cpp header: why float64).
// Activations are time-major ([t][channel]) so each conv tap reads one contiguous input row.
float SileroNet::prob(const float * x, SileroState & st) const {
    SileroState::Impl * s = st.impl();
    if (!impl_ || !s) {
        // a caller bug (the session starts only after the loader set ready); logged once, not per window
        static std::atomic<bool> logged{false};
        if (!logged.exchange(true)) {
            EB_LOGE("vad", "silero: prob() on %s", !impl_ ? "an unloaded net" : "a moved-from state");
        }
        return 0.0f;
    }
    const Impl & w = *impl_;

    double in[kStftIn];
    for (int j = 0; j < kCtx; j++) in[j] = s->ctx[j];
    for (int j = 0; j < kWin; j++) in[kCtx + j] = x[j];
    for (int j = 0; j < kPad; j++) in[kIn + j] = in[kIn - 2 - j];  // reflect: padded[576 + j] = x576[574 - j]

    // STFT: torch.conv1d(x640, forward_basis_buffer, stride=128) -> 258 x 4, then magnitude per bin
    double spec[kFrames][2 * kBins];
    double a[kFrames * kMaxCh];  // activations, [t][ch]
    double b[kFrames * kMaxCh];
    for (int t = 0; t < kFrames; t++) {
        double * acc = spec[t];
        std::fill(acc, acc + 2 * kBins, 0.0);
        for (int n = 0; n < kFilter; n++) {
            const double v = in[t * kHop + n];
            const double * row = &w.stft_t[(size_t) n * 2 * kBins];
            for (int f = 0; f < 2 * kBins; f++) acc[f] += row[f] * v;
        }
        for (int f = 0; f < kBins; f++) {
            const double re = spec[t][f], im = spec[t][kBins + f];
            a[t * kBins + f] = std::sqrt(re * re + im * im);  // sqrt(real ** 2 + imag ** 2)
        }
    }

    // encoder: 4 x (conv1d k=3 pad=1 + bias, ReLU); the SE blocks are identities in 6.2.3
    int t_in = kFrames;
    double * cur = a;
    double * nxt = b;
    for (int e = 0; e < 4; e++) {
        const int cin = w.enc_cin[e], cout = w.enc_cout[e], stride = kEncStride[e];
        const int t_out = (t_in + 2 - kK) / stride + 1;
        for (int to = 0; to < t_out; to++) {
            double * acc = nxt + to * cout;
            std::copy(w.enc_b[e].begin(), w.enc_b[e].end(), acc);
            for (int k = 0; k < kK; k++) {
                const int ti = to * stride + k - 1;
                if (ti < 0 || ti >= t_in) continue;  // zero padding
                const double * src = cur + ti * cin;
                for (int ic = 0; ic < cin; ic++) {
                    const double v = src[ic];
                    if (v == 0.0) continue;  // post-ReLU zeros add nothing
                    const double * row = &w.enc_t[e][((size_t) ic * kK + k) * cout];
                    for (int oc = 0; oc < cout; oc++) acc[oc] += row[oc] * v;
                }
            }
            for (int oc = 0; oc < cout; oc++) acc[oc] = acc[oc] > 0.0 ? acc[oc] : 0.0;
        }
        std::swap(cur, nxt);
        t_in = t_out;
    }
    // 4 frames -> 2 -> 1 -> 1: cur[0..127] is the LSTM input

    // decoder.rnn = LSTMCell(128, 128): gates = (W_ih x + b_ih) + (W_hh h + b_hh), chunks i, f, g, o
    double gi[kGates], gh[kGates];
    std::copy(w.b_ih.begin(), w.b_ih.end(), gi);
    std::copy(w.b_hh.begin(), w.b_hh.end(), gh);
    for (int j = 0; j < kHid; j++) {
        const double xv = cur[j], hv = s->h[j];
        const double * ri = &w.ih_t[(size_t) j * kGates];
        const double * rh = &w.hh_t[(size_t) j * kGates];
        if (xv != 0.0) for (int i = 0; i < kGates; i++) gi[i] += ri[i] * xv;
        if (hv != 0.0) for (int i = 0; i < kGates; i++) gh[i] += rh[i] * hv;
    }
    // decoder.decoder = Dropout (eval: identity), ReLU, Conv1d(128, 1, 1), Sigmoid; the mean over 1 frame is a copy
    double logit = w.out_b;
    for (int j = 0; j < kHid; j++) {
        const double ig = sigmoid(gi[j] + gh[j]);
        const double fg = sigmoid(gi[kHid + j] + gh[kHid + j]);
        const double gg = std::tanh(gi[2 * kHid + j] + gh[2 * kHid + j]);
        const double og = sigmoid(gi[3 * kHid + j] + gh[3 * kHid + j]);
        s->c[j] = fg * s->c[j] + ig * gg;
        s->h[j] = og * std::tanh(s->c[j]);
        logit += w.out_w[j] * (s->h[j] > 0.0 ? s->h[j] : 0.0);
    }
    memcpy(s->ctx, x + kWin - kCtx, sizeof s->ctx);  // self._context = x[..., -64:]
    return (float) sigmoid(logit);
}

// ---- VadParams ----------------------------------------------------------------------------------------------

VadParams VadParams::from(const Settings & s) {
    VadParams p;
    p.endpoint_ms = s.vad_endpoint_ms;
    p.min_speech_ms = s.vad_min_speech_ms;
    p.max_speech_ms = s.vad_max_speech_ms;
    p.pre_roll_ms = s.vad_pre_roll_ms;
    p.playback_pre_roll_ms = s.vad_playback_pre_roll_ms;
    p.long_pre_roll_ms = s.vad_long_pre_roll_ms;
    p.long_pre_roll_after_ms = s.vad_long_pre_roll_after_ms;
    p.tail_pad_ms = s.vad_tail_pad_ms;
    p.speculative_lead_ms = s.vad_speculative_lead_ms;
    p.speculative_long_lead_ms = s.vad_speculative_long_lead_ms;
    p.speculative_long_after_ms = s.vad_speculative_long_after_ms;
    p.start_ms = s.vad_start_ms;
    p.start_gap_windows = s.vad_start_gap_windows;
    p.short_carry_ms = s.vad_short_carry_ms;
    p.threshold = s.silero_threshold;
    p.start_threshold = s.silero_start_threshold;
    return p;
}

// ---- Vad ----------------------------------------------------------------------------------------------------

namespace {
constexpr int kWindowBytes = kWin * 2;  // vad.py:144
constexpr int kWindowMs = 32;           // vad.py:145
constexpr int kFrameMs = 20;            // vad.py:157: the pre-roll deque counts pushes as if each were 20 ms
}  // namespace

struct Vad::State {
    double threshold = 0.5;
    double start_threshold = 0.35;
    double speech_threshold = 0.5;
    size_t pre_roll_max = 1;
    bool playback = false;
    std::deque<std::string> pre_roll;  // whole pushes, newest last (deque(maxlen=...))
    std::string window;                // bytes not yet cut into Silero windows
    std::string segment;
    long long segment_pre_roll_bytes = 0;
    long long segment_carry_bytes = 0;
    bool active = false;
    long long speech_ms = 0;
    long long silence_ms = 0;
    long long start_windows = 0;
    long long start_gaps = 0;
    uint64_t item_seq = 0;
    std::string item_id;
    bool early_sent = false;
    std::string carry;
    long long carry_speech_ms = 0;
    long long carry_age_ms = 0;
};

Vad::Vad(const SileroNet & net, const VadParams & p) : net_(net), p_(p), s_(new State) {
    s_->threshold = p.threshold;                                     // vad.py:149
    s_->start_threshold = std::min(s_->threshold, p.start_threshold);  // vad.py:154-156
    s_->speech_threshold = s_->threshold;
    s_->pre_roll_max =                                               // vad.py:158-164
        (size_t) std::max(1LL, py_floordiv(std::max(p.pre_roll_ms, p.playback_pre_roll_ms), kFrameMs));
    st_.reset();                                                     // vad.py:192 _reset_model
}

Vad::~Vad() = default;

namespace {

// vad.py:397-417, the one trim function behind early and final PCM (byte-identical without a resume)
std::string trimmed_pcm(const std::string & segment, long long silence_ms, long long speech_ms,
                        long long segment_pre_roll_bytes, long long segment_carry_bytes, const VadParams & p) {
    const long long trim_ms = std::max(0LL, silence_ms - p.tail_pad_ms);
    std::string pcm = segment;
    if (trim_ms) {
        const long long cut = std::min((long long) pcm.size(), trim_ms * 32);
        pcm.resize(pcm.size() - (size_t) cut);
    }
    const long long long_keep_bytes = std::max(0LL, (long long) p.long_pre_roll_ms) * 32;
    if (speech_ms >= p.long_pre_roll_after_ms && segment_pre_roll_bytes > long_keep_bytes) {
        const long long excess = segment_pre_roll_bytes - long_keep_bytes;
        if (0 < excess && excess < (long long) pcm.size()) {
            // keep the carry in front; drop only the oldest pre-roll bytes after it (vad.py:413-416)
            const long long start = segment_carry_bytes + excess;
            pcm = py_head(pcm, segment_carry_bytes) + py_tail(pcm, start);
        }
    }
    return pcm;
}

// vad.py:240-256.  `remaining` = len(self._window) at the call, i.e. after the triggering window was cut.
std::string pre_roll_pcm(const std::deque<std::string> & pre_roll, bool playback, const VadParams & p,
                         size_t remaining) {
    std::string pcm;
    for (const std::string & f : pre_roll) pcm += f;  // b"".join(self._pre_roll)
    if (remaining > 0) {
        // the newest push may be only partly consumed: its unconsumed tail comes again with later windows
        pcm = py_head(pcm, std::max(0LL, (long long) pcm.size() - (long long) remaining));
    }
    const long long keep = (long long) (playback ? p.playback_pre_roll_ms : p.pre_roll_ms) * 32;
    // `pcm[-keep:] if len(pcm) > keep else pcm`, quirks included (keep 0 keeps everything)
    return (long long) pcm.size() > keep ? py_tail(pcm, -keep) : pcm;
}

}  // namespace

std::vector<VadEvent> Vad::push(const std::string & pcm_bytes) {
    std::vector<VadEvent> events;
    if (pcm_bytes.empty()) return events;  // vad.py:292-293
    State & s = *s_;
    s.pre_roll.push_back(pcm_bytes);  // vad.py:294, deque maxlen drops the oldest push
    while (s.pre_roll.size() > s.pre_roll_max) s.pre_roll.pop_front();
    s.window += pcm_bytes;  // vad.py:295
    if (!s.carry.empty() && !s.active) {  // vad.py:296-300: the carry ages only while idle
        s.carry_age_ms += (long long) (pcm_bytes.size() / 32);
        if (s.carry_age_ms > p_.short_carry_ms) {
            s.carry.clear();
            s.carry_speech_ms = 0;
        }
    }

    size_t off = 0;  // bytes of s.window cut into windows by this call (vad.py:303-304 deletes them one by one)
    float x[kWin];
    while (s.window.size() - off >= (size_t) kWindowBytes) {  // vad.py:302
        const size_t win_off = off;
        const unsigned char * b = (const unsigned char *) s.window.data() + win_off;
        for (int i = 0; i < kWin; i++) {
            // vad.py:285-286: int16 little-endian, astype(float32) / 32768 (exact: a power of two)
            const int16_t v = (int16_t) (uint16_t) (b[2 * i] | (b[2 * i + 1] << 8));
            x[i] = (float) v / 32768.0f;
        }
        off += kWindowBytes;
        // compared as a double, as Python compares float(np.float32) with the float thresholds
        const double probability = (double) net_.prob(x, st_);
        bool started_now = false;

        if (!s.active) {  // vad.py:310-343
            const double start_threshold = s.playback ? s.threshold : s.start_threshold;
            if (probability >= start_threshold) {
                s.start_windows += 1;
                s.start_gaps = 0;
                if (s.start_windows * kWindowMs >= p_.start_ms) {
                    s.active = true;
                    s.item_seq += 1;
                    s.item_id = "item_" + std::to_string(s.item_seq);
                    s.speech_threshold = start_threshold;  // hysteresis: the opening threshold judges the segment
                    s.segment = s.carry + pre_roll_pcm(s.pre_roll, s.playback, p_, s.window.size() - off);  // vad.py:322
                    s.segment_carry_bytes = (long long) s.carry.size();
                    s.segment_pre_roll_bytes = (long long) s.segment.size() - s.segment_carry_bytes;
                    s.speech_ms = s.carry_speech_ms;
                    s.silence_ms = 0;
                    s.start_gaps = 0;
                    s.carry.clear();
                    s.carry_speech_ms = 0;
                    s.carry_age_ms = 0;
                    started_now = true;
                    VadEvent ev;
                    ev.kind = VadEvent::Kind::Started;
                    ev.item_id = s.item_id;
                    events.push_back(std::move(ev));
                }
            } else if (s.start_windows && s.start_gaps < p_.start_gap_windows) {
                s.start_gaps += 1;  // vad.py:339-340: one dip inside a soft onset does not restart the count
            } else {
                s.start_windows = 0;
                s.start_gaps = 0;
            }
        }

        if (!s.active) continue;  // vad.py:345-346
        // the triggering window is already in the segment through the pre-roll (vad.py:347-348)
        if (!started_now) s.segment.append(s.window, win_off, kWindowBytes);

        if (probability >= s.speech_threshold) {  // vad.py:350-357
            if (s.early_sent) {
                s.early_sent = false;
                VadEvent ev;
                ev.kind = VadEvent::Kind::Resume;
                ev.item_id = s.item_id;
                ev.speech_ms = (int) s.speech_ms;
                events.push_back(std::move(ev));
            }
            s.speech_ms += kWindowMs;
            s.silence_ms = 0;
        } else {
            s.silence_ms += kWindowMs;
        }

        // vad.py:364-387: early ASR before the endpoint; long utterances get the longer lead
        long long lead = p_.speculative_lead_ms;
        if (s.speech_ms >= p_.speculative_long_after_ms) lead = std::max(lead, (long long) p_.speculative_long_lead_ms);
        const long long early_at = std::max(0LL, (long long) p_.endpoint_ms - lead);
        if (!s.early_sent && s.speech_ms >= p_.min_speech_ms && s.silence_ms >= early_at) {
            s.early_sent = true;
            VadEvent ev;
            ev.kind = VadEvent::Kind::Early;
            ev.item_id = s.item_id;
            ev.speech_ms = (int) s.speech_ms;
            ev.pcm = trimmed_pcm(s.segment, s.silence_ms, s.speech_ms, s.segment_pre_roll_bytes,
                                 s.segment_carry_bytes, p_);
            events.push_back(std::move(ev));
        }

        // vad.py:389-394: a final resets everything, so the rest of this push is discarded
        if (s.silence_ms >= p_.endpoint_ms || s.speech_ms >= p_.max_speech_ms) {
            VadEvent ev;  // vad.py:419-436 _final
            ev.kind = VadEvent::Kind::Final;
            ev.item_id = s.item_id;
            ev.speech_ms = (int) s.speech_ms;
            ev.pcm = trimmed_pcm(s.segment, s.silence_ms, s.speech_ms, s.segment_pre_roll_bytes,
                                 s.segment_carry_bytes, p_);
            reset();
            if (!s.playback && !ev.pcm.empty() && ev.speech_ms < p_.min_speech_ms) {
                // too short to be a turn ("停", then a pause): kept for the next segment (vad.py:427-435)
                s.carry = ev.pcm;
                s.carry_speech_ms = ev.speech_ms;
            }
            events.push_back(std::move(ev));
            return events;
        }
    }
    s.window.erase(0, off);
    return events;
}

const std::string & Vad::segment() const {
    return s_->segment;  // cleared by reset(), so empty while idle
}

bool Vad::active() const {
    return s_->active;
}

// vad.py:222-238.  Playback, the thresholds and the item numbering survive.
void Vad::reset() {
    State & s = *s_;
    s.pre_roll.clear();
    s.window.clear();
    s.segment.clear();
    s.segment_pre_roll_bytes = 0;
    s.segment_carry_bytes = 0;
    s.active = false;
    s.speech_ms = 0;
    s.silence_ms = 0;
    s.start_windows = 0;
    s.start_gaps = 0;
    s.item_id.clear();
    s.early_sent = false;
    s.carry.clear();
    s.carry_speech_ms = 0;
    s.carry_age_ms = 0;
    st_.reset();
}

void Vad::set_playback(bool playing) {
    s_->playback = playing;  // vad.py:219-220
}

UtteranceCheck check_one_utterance(const SileroNet & net, const VadParams & p, const int16_t * pcm24, size_t n,
                                   int cover_ms) {
    UtteranceCheck r;
    // 24 -> 16 kHz, linear (test_response.py pcm24k_to_16k: x = 1.5 i, int() of the interpolation)
    const size_t m = n * 2 / 3;
    std::vector<int16_t> x16(m);
    for (size_t i = 0; i < m; i++) {
        const double x = (double) i * 1.5;
        const size_t j = (size_t) x;
        const double a = pcm24[j];
        const double b = j + 1 < n ? pcm24[j + 1] : a;
        x16[i] = (int16_t) (long) (a + (b - a) * (x - (double) j));
    }
    // 20 ms frame RMS
    const size_t step = 320;
    std::vector<double> rms;
    double mx = 0;
    for (size_t i = 0; i < m; i += step) {
        const size_t e = std::min(m, i + step);
        double s2 = 0;
        for (size_t k2 = i; k2 < e; k2++) {
            s2 += (double) x16[k2] * x16[k2];
        }
        rms.push_back(std::sqrt(s2 / (double) (e - i)));
        mx = std::max(mx, rms.back());
    }
    // pauses > 10 frames under 2 % of the loudest frame keep their first and last 5 frames (squeeze_pauses)
    std::vector<int16_t> x;
    x.reserve(m + 16 * 900);
    std::vector<double> kept_rms;
    auto put = [&](size_t f) {
        x.insert(x.end(), x16.begin() + f * step, x16.begin() + std::min(m, (f + 1) * step));
        kept_rms.push_back(rms[f]);
    };
    for (size_t i = 0; i < rms.size();) {
        if (rms[i] >= 0.02 * mx) {
            put(i++);
            continue;
        }
        size_t j = i;
        while (j < rms.size() && rms[j] < 0.02 * mx) {
            j++;
        }
        for (size_t f = i; f < j; f++) {
            if (j - i <= 10 || f < i + 5 || f >= j - 5) {
                put(f);
            }
        }
        i = j;
    }
    int last = 0;
    for (size_t f = 0; f < kept_rms.size(); f++) {
        if (kept_rms[f] >= 0.05 * mx) {
            last = (int) f;
        }
    }
    r.speech_end_ms = (last + 1) * 20;
    x.insert(x.end(), 16 * 900, 0);
    // a final's audio ends where its push ends minus the trimmed silence (endpoint reached in 32 ms windows,
    // minus the tail pad)
    const int trimmed = ((p.endpoint_ms + 31) / 32) * 32 - p.tail_pad_ms;
    Vad vad(net, p);
    for (size_t o = 0; o < x.size(); o += step) {
        const size_t len = std::min(step, x.size() - o);
        for (const VadEvent & ev : vad.push(std::string((const char *) (x.data() + o), len * 2))) {
            if (ev.kind != VadEvent::Kind::Final) {
                continue;
            }
            r.finals++;
            if (ev.speech_ms >= p.min_speech_ms && r.completed++ == 0) {
                r.seg_end_ms = (int) ((o + len) / 16) - trimmed;
            }
        }
    }
    if (r.completed == 0) {
        r.why = "no segment of at least min_speech_ms";
    } else if (r.finals != 1) {
        r.why = std::to_string(r.finals) + " segments";
    } else if (r.speech_end_ms - r.seg_end_ms > cover_ms) {
        r.why = "segment ends " + std::to_string(r.speech_end_ms - r.seg_end_ms) + " ms before the speech";
    }
    r.ok = r.why.empty();
    return r;
}

}  // namespace eb

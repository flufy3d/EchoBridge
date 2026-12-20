// Speech out (phase 3 plan §4.9.3-6): the per-session Pacer (port of src/echobridge/pacer.py) and the
// process-wide TtsWorker (the cache and voice rules of src/echobridge/tts.py VLLMTTSClient, with the
// synthesis in-process through eb::Tts).  Threads, locks and the stop rule: speech.h.
// Phase 4 (phase4_interfaces.md §5.3): frame holes, stall_max_ms, chunk_frames, capped, last_frame_at,
// abort(gen, &st) and the pure classify_dead_air.  Rev. 5 (§5.3 "Rev. 5 additions", A23, D10): the
// leading-silence trim in push_pcm (Pacer::Impl::accept_pcm), HopStats::lead_trim_ms, the all-silent-hop
// release before the padded tail.

#include "speech.h"

#include "config.h"
#include "wav.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <exception>
#include <optional>

namespace eb {

namespace speech_detail {

using Clock = std::chrono::steady_clock;

// pacer.py:30 interval = 0.020
constexpr auto kFrameInterval = std::chrono::milliseconds(20);
constexpr double kFrameMs = 20.0;   // kFrameInterval in ms (one frame of audio)
// s16 mono at 24 kHz
constexpr size_t kBytesPerMs = (size_t) kTtsSampleRate * 2 / 1000;
constexpr size_t kFrameSamples = kFrameBytes / sizeof(int16_t);   // 480
// tts.py:480, 486: a cached PCM goes to the pacer in 4800-byte (100 ms) blocks.  Kept so a cache hit
// meets the queue bound (and a stop) at the same granularity as in Python.
constexpr size_t kHitBlockSamples = 2400;
// tts.py:394 _cache_max
constexpr size_t kLruMax = 8;

inline int64_t now_ns() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now().time_since_epoch()).count();
}

inline double ms_between(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
}

// Rev. 5 (plan §2.10a): one 20 ms frame (480 s16 samples, the engine's native little-endian PCM) is audible at
// RMS >= kTrimAudibleRms, the absolute floor of the plan §6.1 rule (its relative "5 % of the loudest frame"
// part cannot be known while streaming).  Compared as a sum of squares, exact in int64 and in double.
inline bool frame_audible(const char * frame) {
    int64_t ss = 0;
    for (size_t i = 0; i < kFrameSamples; i++) {
        int16_t s;
        memcpy(&s, frame + i * sizeof(int16_t), sizeof(int16_t));
        ss += (int64_t) s * s;
    }
    return (double) ss >= kTrimAudibleRms * kTrimAudibleRms * (double) kFrameSamples;
}

// The job running on the TTS worker (a synthesis or a cache-hit push).  It lives on the worker's stack;
// the pacer holds a pointer to it, under Pacer::mu, between register_job and unregister_job, so abort(),
// a newer begin_hop and stop() can set its flag (speech.h stop rule).  Tts::synthesize polls `stop`
// before every frame.
struct RunningJob {
    uint64_t gen = 0;
    std::atomic<bool> stop{false};
    std::atomic<int64_t> stop_ns{0};   // when stop was first set (the stop-latency stat)

    void request_stop() {
        if (!stop.exchange(true)) {
            stop_ns.store(now_ns());
        }
    }
};

enum class JobStatus { Live, Failed, Dead };

}  // namespace speech_detail

using namespace speech_detail;

// ================================================================================================
// Pacer
// ================================================================================================

struct Pacer::Impl {
    enum class Hop { Idle, Live, Ended };

    PacerSink sink;
    size_t cap_bytes;

    mutable std::mutex mu;                 // Pacer::mu
    std::condition_variable cv_thread;     // the pacer thread: PCM, finish, hop change, stop
    std::condition_variable cv_push;       // push_pcm: room in the queue, hop end, stop
    std::condition_variable cv_finish;     // finish_hop: the hop ended
    std::thread th;
    std::mutex join_mu;                    // two stop() calls never join twice
    bool stopped = false;

    // the current hop; generations only grow (the session's gen fence), so "aborted" is one number
    uint64_t gen = 0;                      // gen of the current (or last) hop; 0 = none yet
    uint64_t aborted_max = 0;              // every gen <= this was aborted
    uint64_t failed_gen = 0;               // the last gen a chunk failed in (tts_failed)
    Hop hop = Hop::Idle;
    HopResult result = HopResult::Done;    // valid once hop == Ended
    bool finishing = false;                // finish_hop ran: no more chunks of gen will be queued
    int pending_chunks = 0;                // chunk_queued - chunk_done
    std::string buf;                       // queued PCM bytes of the hop (the carried remainder included)
    size_t off = 0;                        // read offset into buf
    bool started = false;                  // output_audio.started sent for this hop
    Clock::time_point t_begin{}, deadline{};
    HopStats stats;
    size_t pushed_bytes = 0;               // PCM bytes queued for the hop, post-trim (chunk_frames, phase 4)
    // rev. 5 (D10, plan §2.10a): the hop's leading-silence trim.  While `trimming`, nothing is queued: whole
    // silent frames wait in lead_hold, the bytes of the next, incomplete frame in lead_carry.
    bool trimming = false;                 // the hop has not met its first audible frame yet
    std::string lead_hold;                 // held silent frames, oldest first (<= kLeadKeepFrames whole frames)
    std::string lead_carry;                // pushed bytes not yet a whole frame (< kFrameBytes)
    RunningJob * job = nullptr;            // the worker's running job on this pacer (stop rule)

    Impl(PacerSink s, int queue_ms)
        : sink(std::move(s)), cap_bytes(std::max<size_t>(kFrameBytes, (size_t) std::max(queue_ms, 0) * kBytesPerMs)) {}

    bool live(uint64_t g) const { return !stopped && hop == Hop::Live && g == gen; }
    size_t queued() const { return buf.size() - off; }

    void compact() {
        if (off == buf.size()) {
            buf.clear();
            off = 0;
        } else if (off >= 65536 && off * 2 >= buf.size()) {
            buf.erase(0, off);
            off = 0;
        }
    }

    // Stops the worker's running job if it belongs to gen <= g.
    void stop_job_upto(uint64_t g) {
        if (job && job->gen <= g) {
            job->request_stop();
        }
    }

    // Ends the current hop: queued PCM dropped (and the trim's held bytes), nothing more is sent for gen,
    // every waiter woken.
    void end_hop(HopResult r) {
        hop = Hop::Ended;
        result = r;
        buf.clear();
        off = 0;
        trimming = false;
        lead_hold.clear();
        lead_carry.clear();
        finishing = false;
        if (r != HopResult::Done) {
            stop_job_upto(gen);   // SendFailed / Aborted / TtsFailed: gen's TTS work is over too
        }
        cv_finish.notify_all();
        cv_push.notify_all();
        cv_thread.notify_all();
    }

    // Queues PCM for the live hop (the frame queue proper; frame indices count these bytes).
    void enqueue(const char * p, size_t nbytes) {
        buf.append(p, nbytes);
        pushed_bytes += nbytes;
    }

    // Rev. 5: ends the trim for the hop: the held frames (oldest first) and the carry are queued as they are.
    // Called at the first audible frame (the carry is then that frame) and, for a hop that never had one, at
    // its end before the padded tail (run(), the all-silent-hop release).
    void release_lead() {
        enqueue(lead_hold.data(), lead_hold.size());
        enqueue(lead_carry.data(), lead_carry.size());
        lead_hold.clear();
        lead_carry.clear();
        trimming = false;
    }

    // push_pcm's bytes for the live hop (rev. 5, D10, plan §2.10a).  While trimming, the bytes complete
    // frames on the hop's own 960-byte grid (the carry keeps a remainder below 960 B, as the queue does
    // after the trim); each complete frame is tested: a silent one enters the kLeadKeepFrames ring and the
    // frame it pushes out is dropped (lead_trim_ms += 20); the first audible one releases the ring, itself
    // and the rest of the push.  Nothing after that frame is ever tested or dropped.
    void accept_pcm(const char * p, size_t nbytes) {
        while (trimming && nbytes > 0) {
            const size_t take = std::min(kFrameBytes - lead_carry.size(), nbytes);
            lead_carry.append(p, take);
            p += take;
            nbytes -= take;
            if (lead_carry.size() < kFrameBytes) {
                break;   // the push ended inside a frame
            }
            if (frame_audible(lead_carry.data())) {
                release_lead();
            } else {
                lead_hold.append(lead_carry);
                lead_carry.clear();
                if (lead_hold.size() > (size_t) kLeadKeepFrames * kFrameBytes) {
                    lead_hold.erase(0, kFrameBytes);
                    stats.lead_trim_ms += kFrameMs;
                }
            }
        }
        if (nbytes > 0) {
            enqueue(p, nbytes);
        }
    }

    JobStatus job_status_locked(uint64_t g) const {
        if (stopped || g <= aborted_max || g != gen) {
            // aborted, stale (older than the current hop) or never begun
            return JobStatus::Dead;
        }
        if (hop == Hop::Live) {
            return JobStatus::Live;
        }
        if (hop == Hop::Ended && result == HopResult::TtsFailed) {
            return JobStatus::Failed;
        }
        return JobStatus::Dead;   // Aborted, SendFailed, or a job queued after its hop finished
    }

    JobStatus job_status(uint64_t g) const {
        std::lock_guard<std::mutex> lk(mu);
        return job_status_locked(g);
    }

    // Worker thread, before a job runs.  A gen that died between the worker's status check and this
    // call gets its stop flag here, under the same lock abort() takes, so no abort can be missed.
    void register_job(RunningJob * rj) {
        std::lock_guard<std::mutex> lk(mu);
        job = rj;
        if (job_status_locked(rj->gen) != JobStatus::Live) {
            rj->request_stop();
        }
    }

    void unregister_job(RunningJob * rj) {
        std::lock_guard<std::mutex> lk(mu);
        if (job == rj) {
            job = nullptr;
        }
    }

    // TtsWorker::stop(): a push_pcm blocked on a full queue re-checks its job's stop flag.
    void wake() {
        std::lock_guard<std::mutex> lk(mu);
        cv_push.notify_all();
    }

    // The sink runs with Pacer::mu released (lock order Session::mu -> Pacer::mu).  A thread function
    // must not let an exception out: a throwing sink counts as a failed send.
    bool call_started(uint64_t g) {
        if (!sink.started) {
            return true;
        }
        try {
            return sink.started(g);
        } catch (const std::exception & e) {
            EB_LOGE("pacer", "started sink threw: %s", e.what());
        } catch (...) {
            EB_LOGE("pacer", "started sink threw");
        }
        return false;
    }

    bool call_frame(uint64_t g, const uint8_t * f) {
        if (!sink.frame) {
            return true;
        }
        try {
            return sink.frame(g, f);
        } catch (const std::exception & e) {
            EB_LOGE("pacer", "frame sink threw: %s", e.what());
        } catch (...) {
            EB_LOGE("pacer", "frame sink threw");
        }
        return false;
    }

    void call_done(uint64_t g) {
        if (!sink.done) {
            return;
        }
        try {
            sink.done(g);
        } catch (const std::exception & e) {
            EB_LOGE("pacer", "done sink threw: %s", e.what());
        } catch (...) {
            EB_LOGE("pacer", "done sink threw");
        }
    }

    void run();
};

// pacer.py:66-118 AudioPacer._run, one loop for the session's lifetime instead of one task per hop.
void Pacer::Impl::run() {
    std::unique_lock<std::mutex> lk(mu);
    std::array<uint8_t, kFrameBytes> frame{};
    while (!stopped) {
        if (hop != Hop::Live) {
            cv_thread.wait(lk);
            continue;
        }
        const uint64_t g = gen;
        const size_t avail = queued();
        bool padded = false;   // the hop's padded tail frame (never checked for a hole, phase 4)
        if (avail >= kFrameBytes) {
            // pacer.py:98-110: frames are cut from the carried bytes; the remainder waits for the next
            // push instead of being padded (padding every read was an audible click every ~2 s)
            memcpy(frame.data(), buf.data() + off, kFrameBytes);
            off += kFrameBytes;
            compact();
            cv_push.notify_all();
        } else if (finishing && pending_chunks == 0) {
            if (trimming) {
                // rev. 5: the hop's last chunk ended and no frame was audible (nothing is queued while
                // trimming): the held frames and the remainder go out before the padded tail, so the hop keeps
                // the Phase 3 shape (started, frames, done).  Here, not in finish_hop itself, because chunks
                // still pending at that call keep the trim until they end.
                release_lead();
                continue;
            }
            if (avail == 0) {
                // pacer.py:116-117: audio.done only if started; it follows the last frame's interval
                if (started) {
                    lk.unlock();
                    call_done(g);
                    lk.lock();
                }
                if (live(g)) {
                    end_hop(HopResult::Done);
                }
                continue;
            }
            // pacer.py:111-115: the end of the hop is the only place padding is allowed
            memcpy(frame.data(), buf.data() + off, avail);
            memset(frame.data() + avail, 0, kFrameBytes - avail);
            off += avail;
            compact();
            padded = true;
        } else {
            cv_thread.wait(lk);
            continue;
        }

        // pacer.py:73-82: started goes out lazily, immediately before frame 0.
        // From here the call is in flight with Pacer::mu released, so an abort(g) under Session::mu can
        // land before the sink gets Session::mu.  Python never sends after pacer.cancel() (pacer.py:62-64,
        // session.py:1294: the task is cancelled at its await on the send lock); here the sink's
        // live(g) check under Session::mu refuses the call instead (speech.h PacerSink).
        const bool first = !started;
        lk.unlock();
        bool ok = true;
        bool started_sent = false;
        if (first) {
            ok = started_sent = call_started(g);
        }
        if (ok) {
            ok = call_frame(g, frame.data());
        }
        const auto now = Clock::now();
        lk.lock();
        if (!live(g)) {
            continue;   // aborted, a newer hop or stop() during the send: nothing more for g
        }
        if (started_sent) {
            started = true;
        }
        if (!ok) {
            end_hop(HopResult::SendFailed);   // pacer.py:109-110: a stale send stops the hop
            continue;
        }
        stats.frames++;
        if (stats.frames == 1) {
            stats.first_frame_ms = ms_between(t_begin, now);
        }
        // phase 4 (interfaces §5.3): `deadline` is still this frame's scheduled send time.  Frame 0's wait
        // (the first PCM) and the padded tail are not stalls.
        if (!padded && stats.frames >= 2) {
            const double late = ms_between(deadline, now);
            stats.stall_max_ms = std::max(stats.stall_max_ms, std::max(0.0, late));
            if (late >= kDeadAirMs) {
                stats.holes.push_back(FrameHole{deadline, late, stats.frames - 1});
            }
        }
        stats.last_frame_at = now;
        // pacer.py:83-90: a fixed 20 ms deadline; when behind, restart the clock from now instead of
        // bursting to catch up, so the client is never more than one frame ahead
        deadline += kFrameInterval;
        if (deadline > now) {
            cv_thread.wait_until(lk, deadline, [&] { return !live(g); });
        } else {
            deadline = now;
            stats.underruns++;
        }
    }
}

Pacer::Pacer(PacerSink sink, int queue_ms) : impl_(new Impl(std::move(sink), queue_ms)) {
    Impl * p = impl_.get();
    impl_->th = std::thread([p] { p->run(); });
}

Pacer::~Pacer() {
    stop();
}

void Pacer::stop() {
    Impl & im = *impl_;
    {
        std::lock_guard<std::mutex> lk(im.mu);
        if (!im.stopped) {
            im.stopped = true;
            if (im.job) {
                im.job->request_stop();
            }
            if (im.hop == Impl::Hop::Live) {
                im.end_hop(HopResult::Aborted);
            }
            im.cv_thread.notify_all();
            im.cv_push.notify_all();
            im.cv_finish.notify_all();
        }
    }
    std::lock_guard<std::mutex> jl(im.join_mu);
    if (im.th.joinable() && im.th.get_id() != std::this_thread::get_id()) {
        im.th.join();
    }
}

void Pacer::begin_hop(uint64_t g) {
    Impl & im = *impl_;
    std::lock_guard<std::mutex> lk(im.mu);
    if (im.stopped) {
        return;
    }
    if (g <= im.gen) {
        EB_LOGW("pacer", "begin_hop(%llu) ignored: hop %llu is not older", (unsigned long long) g,
                (unsigned long long) im.gen);
        return;
    }
    // the older hop, if still playing, ends like an abort: no audio.done, its TTS job stops
    im.stop_job_upto(g - 1);
    im.gen = g;
    im.hop = Impl::Hop::Live;
    im.result = HopResult::Done;
    im.finishing = false;
    im.pending_chunks = 0;
    im.buf.clear();
    im.off = 0;
    im.started = false;
    im.stats = HopStats{};   // chunk_frames and capped ordinals restart per hop
    im.pushed_bytes = 0;
    im.trimming = true;      // rev. 5: every hop (= every response) starts with its leading-silence trim
    im.lead_hold.clear();
    im.lead_carry.clear();
    im.t_begin = im.deadline = Clock::now();   // pacer.py:68: the clock starts with the hop
    if (g <= im.aborted_max) {
        // a cancel landed between begin_turn and this call: the hop is born aborted
        im.end_hop(HopResult::Aborted);
    }
    im.cv_finish.notify_all();   // a finish_hop of the older gen returns Aborted
    im.cv_push.notify_all();
    im.cv_thread.notify_all();
}

void Pacer::chunk_queued(uint64_t g) {
    Impl & im = *impl_;
    std::lock_guard<std::mutex> lk(im.mu);
    if (im.live(g)) {
        im.pending_chunks++;
    }
}

HopResult Pacer::finish_hop(uint64_t g, HopStats * out) {
    Impl & im = *impl_;
    std::unique_lock<std::mutex> lk(im.mu);
    if (im.live(g)) {
        im.finishing = true;
        im.cv_thread.notify_all();
    }
    auto outcome = [&]() -> std::optional<HopResult> {
        if (g == im.gen && im.hop == Impl::Hop::Ended) {
            return im.result;
        }
        if (im.live(g)) {
            return std::nullopt;
        }
        return HopResult::Aborted;   // a newer hop, stop(), or a gen that never began
    };
    im.cv_finish.wait(lk, [&] { return outcome().has_value(); });
    if (out && g == im.gen) {
        *out = im.stats;
    }
    return *outcome();
}

bool Pacer::push_pcm(uint64_t g, const int16_t * pcm, size_t n) {
    Impl & im = *impl_;
    std::unique_lock<std::mutex> lk(im.mu);
    auto job_stopped = [&] { return im.job && im.job->gen == g && im.job->stop.load(); };
    // asyncio.Queue.put semantics (pacer.py:49-51): wait for room, then the whole push goes in, so a
    // push larger than the bound cannot wait forever
    im.cv_push.wait(lk, [&] { return !im.live(g) || im.queued() < im.cap_bytes || job_stopped(); });
    if (!im.live(g) || job_stopped()) {
        return false;
    }
    if (n > 0) {
        const size_t queued_before = im.pushed_bytes;
        im.accept_pcm(reinterpret_cast<const char *>(pcm), n * sizeof(int16_t));   // rev. 5: the trim
        if (im.pushed_bytes != queued_before) {
            im.cv_thread.notify_all();
        }
    }
    return true;
}

void Pacer::chunk_done(uint64_t g, bool ok, bool capped) {
    Impl & im = *impl_;
    std::lock_guard<std::mutex> lk(im.mu);
    if (!im.live(g)) {
        return;
    }
    // phase 4 (interfaces §5.3): floor, not ceiling: a remainder below 960 B rides in the next chunk's first
    // frame (the junction frame), so the entry is that frame's index.  Rev. 5: queued (post-trim) bytes only,
    // so a chunk that ends while the hop is still trimming gets the frames queued so far (0 when none).
    im.stats.chunk_frames.push_back((int) (im.pushed_bytes / kFrameBytes));
    if (capped) {
        im.stats.capped.push_back((int) im.stats.chunk_frames.size() - 1);
    }
    if (im.pending_chunks > 0) {
        im.pending_chunks--;
    }
    if (!ok) {
        // session.py:1279-1282: a TTS failure cancels the pacer at once, before output_text.done; here
        // the pacer stops gen itself and the turn sees TtsFailed / tts_failed(gen)
        im.failed_gen = g;
        im.end_hop(HopResult::TtsFailed);
        return;
    }
    im.cv_thread.notify_all();
}

void Pacer::abort(uint64_t g, HopStats * out) {
    Impl & im = *impl_;
    std::lock_guard<std::mutex> lk(im.mu);
    if (g > im.aborted_max) {
        im.aborted_max = g;
    }
    im.stop_job_upto(g);
    if (im.hop == Impl::Hop::Live && im.gen <= g) {
        im.end_hop(HopResult::Aborted);
    }
    im.cv_push.notify_all();
    // phase 4: the hop's stats as finish_hop copies them (only for the current gen, live or ended); the
    // pacer thread re-checks live(g) before it counts a frame, so nothing changes them after this point
    if (out && g != 0 && g == im.gen) {
        *out = im.stats;
    }
}

bool Pacer::live(uint64_t g) const {
    const Impl & im = *impl_;
    std::lock_guard<std::mutex> lk(im.mu);
    return im.live(g);
}

bool Pacer::tts_failed(uint64_t g) const {
    const Impl & im = *impl_;
    std::lock_guard<std::mutex> lk(im.mu);
    return g != 0 && im.failed_gen == g;
}

// ================================================================================================
// Dead-air attribution (phase4_interfaces.md §5.3, A6; plan §6.1 / §6.2)
// ================================================================================================

const char * dead_air_class_name(DeadAirClass c) {
    switch (c) {
        case DeadAirClass::WaitOk: return "wait_ok";
        case DeadAirClass::WaitRetried: return "wait_retried";
        case DeadAirClass::Gateway: return "gateway";
        case DeadAirClass::Fail: return "fail";
        case DeadAirClass::Runaway: return "runaway";
    }
    return "?";
}

int DeadAirCounts::total() const {
    int t = 0;
    for (int v : n) {
        t += v;
    }
    return t;
}

DeadAirCounts classify_dead_air(const DeadAirInput & in) {
    DeadAirCounts c;
    if (!in.st) {
        return c;
    }
    const HopStats & st = *in.st;
    auto add = [&](DeadAirClass k) { c.n[(int) k]++; };
    // fail: the silence from the last frame's end to the failure decision (the pacer sends nothing after
    // pacer_->abort, so no frame closes it)
    if (in.t_failed && st.frames >= 1 &&
        ms_between(st.last_frame_at + kFrameInterval, *in.t_failed) >= kDeadAirMs) {
        add(DeadAirClass::Fail);
    }
    // runaway: P's own chunk (ordinal 0 when P was spoken) ended at the frame cap
    if (in.phrase_spoken && std::find(st.capped.begin(), st.capped.end(), 0) != st.capped.end()) {
        add(DeadAirClass::Runaway);
    }
    for (const FrameHole & h : st.holes) {
        // a hole inside P's own frames is never provider wait (the junction rule, F48); while P's chunk has
        // not ended, every hole is inside P
        if (in.phrase_spoken && (st.chunk_frames.empty() || h.frame < st.chunk_frames[0])) {
            add(DeadAirClass::Gateway);
        } else if (!in.t_release || h.start < *in.t_release) {
            add(in.clean_request ? DeadAirClass::WaitOk : DeadAirClass::WaitRetried);
        } else {
            add(DeadAirClass::Gateway);
        }
    }
    return c;
}

// ================================================================================================
// TtsWorker
// ================================================================================================

struct TtsWorker::Impl {
    using Pcm = std::vector<int16_t>;
    using PcmPtr = std::shared_ptr<const Pcm>;
    using Key = std::pair<std::string, std::string>;   // (resolved voice, chunk), tts.py:473-474
    using LruList = std::list<std::pair<Key, PcmPtr>>; // front = most recently used

    struct Job {
        std::shared_ptr<Pacer> pacer;
        uint64_t gen = 0;
        std::shared_ptr<const std::atomic<bool>> cancel;
        std::string voice;
        std::string chunk;
        Clock::time_point submitted{};
    };

    std::unique_ptr<Tts> tts;
    const std::string default_voice;
    const bool fail_session_jobs;

    // loader thread before start(); read-only afterwards (the thread start orders the writes)
    SynthFn synth_fn;                      // set_synth_for_test: stands in for Tts::synthesize
    std::map<std::string, Pcm> pins;       // voice -> kGreeting PCM
    std::set<std::string> usable;          // voices whose pin succeeded
    std::atomic<bool> started{false};

    mutable std::mutex mu;                 // TtsWorker::mu: queue, LRU, stats, running
    std::condition_variable cv;
    std::deque<Job> queue;
    bool stopping = false;
    LruList lru;
    std::map<Key, LruList::iterator> lru_index;
    RunningJob * running = nullptr;        // the job in flight (TtsWorker::stop sets its flag)
    std::shared_ptr<Pacer> running_pacer;
    Stats stats;
    std::thread th;
    std::mutex join_mu;

    Impl(std::unique_ptr<Tts> t, std::string def, bool fail)
        : tts(std::move(t)), default_voice(std::move(def)), fail_session_jobs(fail) {}

    std::string resolve(const std::string & voice) const {
        return usable.count(voice) ? voice : default_voice;
    }

    bool synthesize(const std::string & text, const std::string & voice, const Tts::ChunkFn & on_chunk, TtsStats * st,
                    const std::atomic<bool> * stop) {
        if (synth_fn) {
            return synth_fn(text, voice, on_chunk, st, stop);
        }
        return tts && tts->synthesize(text, voice, on_chunk, st, stop);
    }

    static Pacer::Impl & pacer_impl(Pacer & p) { return *p.impl_; }

    bool cancelled(const Job & job) const { return job.cancel && job.cancel->load(); }

    // The session pairs every ctx->cancel with pacer_->abort(gen) (speech.h).  Aborting here as well
    // costs nothing (abort is idempotent) and keeps finish_hop from waiting on a skipped job's
    // chunk_done should a cancel ever arrive alone.
    void abort_for_cancel(const Job & job) { job.pacer->abort(job.gen); }

    PcmPtr lru_get(const Key & key) {
        std::lock_guard<std::mutex> lk(mu);
        auto it = lru_index.find(key);
        if (it == lru_index.end()) {
            return nullptr;
        }
        lru.splice(lru.begin(), lru, it->second);   // tts.py:485 move_to_end
        stats.lru_hits++;
        return it->second->second;
    }

    void lru_put(const Key & key, Pcm pcm) {
        auto value = std::make_shared<const Pcm>(std::move(pcm));
        std::lock_guard<std::mutex> lk(mu);
        auto it = lru_index.find(key);
        if (it != lru_index.end()) {
            it->second->second = value;
            lru.splice(lru.begin(), lru, it->second);
            return;
        }
        lru.emplace_front(key, value);
        lru_index[key] = lru.begin();
        // tts.py:495-498: evict the least recently used beyond 8
        while (lru.size() > kLruMax) {
            lru_index.erase(lru.back().first);
            lru.pop_back();
        }
    }

    void run();
    void run_job(Job & job);
    // Pushes a cached PCM in 4800-byte blocks.  false: the job was stopped.
    bool play(const Job & job, RunningJob & rj, const Pcm & pcm);
};

void TtsWorker::Impl::run() {
    for (;;) {
        Job job;
        {
            std::unique_lock<std::mutex> lk(mu);
            cv.wait(lk, [&] { return stopping || !queue.empty(); });
            if (stopping) {
                return;   // stop() took the queue
            }
            job = std::move(queue.front());
            queue.pop_front();
        }
        try {
            run_job(job);
        } catch (const std::exception & e) {
            EB_LOGE("tts", "job of gen %llu threw: %s", (unsigned long long) job.gen, e.what());
            job.pacer->chunk_done(job.gen, false);
        } catch (...) {
            EB_LOGE("tts", "job of gen %llu threw", (unsigned long long) job.gen);
            job.pacer->chunk_done(job.gen, false);
        }
        // job (and maybe the last Pacer reference) is released here, with no lock held
    }
}

bool TtsWorker::Impl::play(const Job & job, RunningJob & rj, const Pcm & pcm) {
    for (size_t o = 0; o < pcm.size(); o += kHitBlockSamples) {
        if (rj.stop.load()) {
            return false;
        }
        if (cancelled(job)) {
            rj.request_stop();
            abort_for_cancel(job);
            return false;
        }
        const size_t n = std::min(kHitBlockSamples, pcm.size() - o);
        if (!job.pacer->push_pcm(job.gen, pcm.data() + o, n)) {
            rj.request_stop();
            return false;
        }
        std::lock_guard<std::mutex> lk(mu);
        stats.pcm_bytes += n * sizeof(int16_t);
    }
    return !rj.stop.load();
}

void TtsWorker::Impl::run_job(Job & job) {
    Pacer::Impl & pi = pacer_impl(*job.pacer);

    // stop rule, queued part: skipped with no chunk_done (the hop is over)
    const JobStatus status = pi.job_status(job.gen);
    if (status == JobStatus::Dead || cancelled(job)) {
        if (status != JobStatus::Dead) {
            abort_for_cancel(job);
        }
        std::lock_guard<std::mutex> lk(mu);
        stats.cancelled++;
        return;
    }
    // a failed chunk ends the gen: the rest of its queued chunks are dropped, failed (§4.9.3)
    if (status == JobStatus::Failed) {
        {
            std::lock_guard<std::mutex> lk(mu);
            stats.dropped_after_failure++;
        }
        job.pacer->chunk_done(job.gen, false);
        return;
    }
    // FAULT_INJECT=tts_fail (§3.4): every session job fails, cache hits included, without synthesize()
    if (fail_session_jobs) {
        {
            std::lock_guard<std::mutex> lk(mu);
            stats.synth_failed++;
        }
        job.pacer->chunk_done(job.gen, false);
        return;
    }
    // tts.py:470-472: an empty text synthesizes nothing and is not an error
    if (job.chunk.empty()) {
        job.pacer->chunk_done(job.gen, true);
        return;
    }

    // tts.py:372-379, 412-419: an unknown voice, or one without a usable reference, speaks with the
    // default voice
    const std::string voice = resolve(job.voice);
    const Key key{voice, job.chunk};

    RunningJob rj;
    rj.gen = job.gen;
    // The pacer and TtsWorker::stop() hold pointers to rj while it runs.  The guard takes them back on
    // every exit, an exception included, before rj leaves the stack.
    struct Registration {
        Impl & w;
        Pacer::Impl & pi;
        RunningJob & rj;
        bool active = true;
        Registration(Impl & w_, Pacer::Impl & pi_, RunningJob & rj_, const std::shared_ptr<Pacer> & pacer)
            : w(w_), pi(pi_), rj(rj_) {
            {
                std::lock_guard<std::mutex> lk(w.mu);
                w.running = &rj;
                w.running_pacer = pacer;
                if (w.stopping) {
                    rj.request_stop();
                }
            }
            pi.register_job(&rj);
        }
        // Returns whether the worker is shutting down.
        bool release() {
            active = false;
            pi.unregister_job(&rj);
            std::shared_ptr<Pacer> drop;   // released after the lock (never the last reference: the job holds one)
            std::lock_guard<std::mutex> lk(w.mu);
            w.running = nullptr;
            drop.swap(w.running_pacer);
            return w.stopping;
        }
        ~Registration() {
            if (active) {
                release();
            }
        }
    } reg(*this, pi, rj, job.pacer);
    auto finish_running = [&]() -> bool { return reg.release(); };

    // tts.py:475-482: the pinned greeting first, so the 8-entry LRU can never evict it
    PcmPtr hit;
    const Pcm * cached = nullptr;
    if (job.chunk == kGreeting) {
        auto it = pins.find(voice);
        if (it != pins.end()) {
            cached = &it->second;
            std::lock_guard<std::mutex> lk(mu);
            stats.pinned_hits++;
        }
    }
    // tts.py:483-488: then the LRU
    if (!cached) {
        hit = lru_get(key);
        cached = hit.get();
    }
    if (cached) {
        const bool ok = play(job, rj, *cached);
        const bool worker_stopping = finish_running();
        if (!ok) {
            std::lock_guard<std::mutex> lk(mu);
            stats.stopped++;
        }
        if (ok) {
            job.pacer->chunk_done(job.gen, true);
        } else if (worker_stopping) {
            job.pacer->chunk_done(job.gen, false);   // shutdown: the job did not complete
        }
        return;
    }

    // tts.py:489-498: synthesize, stream into the pacer as it comes, keep a complete result
    Pcm collected;
    Pcm s16;
    bool first = true;
    double first_ms = 0;
    bool chunk_threw = false;
    auto on_chunk = [&](const float * pcm, size_t n) {
        if (rj.stop.load()) {
            return;
        }
        if (cancelled(job)) {
            rj.request_stop();
            abort_for_cancel(job);
            return;
        }
        try {
            s16.resize(n);
            float_to_s16(pcm, n, s16.data());
            collected.insert(collected.end(), s16.begin(), s16.end());
            if (first) {
                first = false;
                first_ms = ms_between(job.submitted, Clock::now());   // handed to push_pcm
            }
            if (!job.pacer->push_pcm(job.gen, s16.data(), n)) {
                rj.request_stop();
                return;
            }
            std::lock_guard<std::mutex> lk(mu);
            stats.pcm_bytes += n * sizeof(int16_t);
        } catch (const std::exception & e) {
            // never through Tts::synthesize: end this job as a failure instead
            EB_LOGE("tts", "on_chunk threw: %s", e.what());
            chunk_threw = true;
            rj.request_stop();
        }
    };
    TtsStats ts;
    bool ok = false;
    if (!rj.stop.load()) {
        ok = synthesize(job.chunk, voice, on_chunk, &ts, &rj.stop);
    }
    const int64_t t_ret = now_ns();
    const bool worker_stopping = finish_running();
    if (chunk_threw) {
        {
            std::lock_guard<std::mutex> lk(mu);
            stats.synth_failed++;
        }
        job.pacer->chunk_done(job.gen, false);
        return;
    }
    const bool stopped = rj.stop.load();
    // the frame-cap condition, once: the WARN below and chunk_done's `capped` (phase 4, interfaces §5.3)
    const bool capped = ok && !stopped && !ts.cancelled && !ts.eos;
    // p3_tts_runaway/VERIFY.md: only a synthesis that ended on the codec EOS is replayed; one cut by the frame
    // cap (a sampled run that never reached EOS, tts.h TtsParams::frame_budget_*) is played once and synthesized
    // afresh next time
    if (ok && !stopped && !ts.cancelled && ts.eos && !collected.empty()) {
        lru_put(key, std::move(collected));
    } else if (capped) {
        EB_LOGW("tts", "synthesis hit the frame cap, not cached: voice=%s bytes=%zu frames=%d frame_limit=%d "
                "text_tokens=%d", voice.c_str(), job.chunk.size(), ts.frames, ts.frame_limit, ts.text_tokens);
    }
    {
        std::lock_guard<std::mutex> lk(mu);
        if (stopped) {
            stats.stopped++;
            const int64_t t_stop = rj.stop_ns.load();
            stats.last_stop_ms = t_stop > 0 ? (double) (t_ret - t_stop) / 1e6 : 0.0;
        } else if (ok) {
            stats.synth_ok++;
            stats.last_first_chunk_ms = first_ms;
        } else {
            stats.synth_failed++;
        }
    }
    EB_LOGD("tts", "job gen=%llu voice=%s bytes=%zu ok=%d stopped=%d frames=%d prefill_ms=%.1f first_chunk_ms=%.1f "
            "total_ms=%.1f submit_to_first_pcm_ms=%.1f",
            (unsigned long long) job.gen, voice.c_str(), job.chunk.size(), ok ? 1 : 0, stopped ? 1 : 0, ts.frames,
            ts.prefill_ms, ts.first_chunk_ms, ts.total_ms, first_ms);
    if (stopped) {
        if (worker_stopping) {
            job.pacer->chunk_done(job.gen, false);
        }
        return;   // the pacer stopped it: the hop is over, no chunk_done
    }
    if (!ok) {
        EB_LOGW("tts", "synthesis failed gen=%llu voice=%s bytes=%zu", (unsigned long long) job.gen, voice.c_str(),
                job.chunk.size());
    }
    job.pacer->chunk_done(job.gen, ok, capped);
}

TtsWorker::TtsWorker(std::unique_ptr<Tts> tts, std::string default_voice, bool fail_session_jobs)
    : default_voice_(default_voice), impl_(new Impl(std::move(tts), std::move(default_voice), fail_session_jobs)) {}

TtsWorker::~TtsWorker() {
    stop();
}

Tts & TtsWorker::tts() {
    return *impl_->tts;
}

bool TtsWorker::pin_greeting(const std::string & voice, TtsStats * stats, const PinCheck & check, int attempts) {
    Impl & im = *impl_;
    if (im.started.load()) {
        EB_LOGE("tts", "pin_greeting(%s) after start(): refused (the worker thread owns the Tts)", voice.c_str());
        return false;
    }
    Impl::Pcm kept;
    TtsStats kept_st;
    bool accepted = false;
    int tries = 0;
    double all_ms = 0;
    for (int a = 1; a <= std::max(1, attempts) && !accepted; a++) {
        Impl::Pcm pcm;
        TtsStats st;
        tries = a;
        const bool ok = im.synthesize(kGreeting, voice, [&](const float * f, size_t n) {
            const size_t o = pcm.size();
            pcm.resize(o + n);
            float_to_s16(f, n, pcm.data() + o);
        }, &st, nullptr);
        all_ms += st.total_ms;
        if (!ok || pcm.empty()) {
            EB_LOGW("tts", "greeting synthesis failed voice=%s attempt=%d/%d", voice.c_str(), a, attempts);
            continue;
        }
        std::string why;
        accepted = !check || check(pcm, st, &why);
        if (!accepted) {
            EB_LOGW("tts", "greeting rendering rejected voice=%s attempt=%d/%d: %s", voice.c_str(), a, attempts,
                    why.c_str());
        }
        // the fallback (nothing accepted) is the first rendering that ended on the codec EOS, else the first one
        if (accepted || kept.empty() || (st.eos && !kept_st.eos)) {
            kept = std::move(pcm);
            kept_st = std::move(st);
        }
    }
    if (stats) {
        *stats = kept_st;
    }
    // tts.py:541-548: pinned only if the synthesis gave audio; a failure is logged, not raised
    if (kept.empty()) {
        EB_LOGW("tts", "greeting pin failed voice=%s", voice.c_str());
        im.pins.erase(voice);
        im.usable.erase(voice);
        return false;
    }
    if (!accepted) {
        EB_LOGW("tts", "greeting pinned voice=%s although no rendering passed the check in %d attempts", voice.c_str(),
                tries);
    }
    const double audio_ms = (double) kept.size() * 1000.0 / kTtsSampleRate;
    im.pins[voice] = std::move(kept);
    im.usable.insert(voice);
    EB_LOGI("tts", "greeting pinned voice=%s attempts=%d synth_ms=%.0f (all attempts %.0f) first_chunk_ms=%.0f "
            "audio_ms=%.0f", voice.c_str(), tries, kept_st.total_ms, all_ms, kept_st.first_chunk_ms, audio_ms);
    return true;
}

void TtsWorker::set_synth_for_test(SynthFn fn) {
    Impl & im = *impl_;
    if (im.started.load()) {
        EB_LOGE("tts", "set_synth_for_test after start(): refused");
        return;
    }
    im.synth_fn = std::move(fn);
}

void TtsWorker::start() {
    Impl & im = *impl_;
    std::lock_guard<std::mutex> jl(im.join_mu);
    if (im.started.exchange(true)) {
        return;
    }
    Impl * p = impl_.get();
    im.th = std::thread([p] { p->run(); });
}

void TtsWorker::stop() {
    Impl & im = *impl_;
    std::deque<Impl::Job> dropped;
    std::shared_ptr<Pacer> pacer;
    {
        std::lock_guard<std::mutex> lk(im.mu);
        im.stopping = true;
        dropped.swap(im.queue);
        if (im.running) {
            im.running->request_stop();
        }
        pacer = im.running_pacer;
        im.cv.notify_all();
    }
    if (pacer) {
        Impl::pacer_impl(*pacer).wake();   // a push blocked on a full queue sees the stop flag
    }
    for (auto & j : dropped) {
        j.pacer->chunk_done(j.gen, false);
    }
    std::lock_guard<std::mutex> jl(im.join_mu);
    if (im.th.joinable() && im.th.get_id() != std::this_thread::get_id()) {
        im.th.join();
    }
}

void TtsWorker::submit(std::shared_ptr<Pacer> pacer, uint64_t gen, std::shared_ptr<const std::atomic<bool>> cancel,
                       const std::string & voice, std::string chunk) {
    if (!pacer) {
        return;
    }
    Impl & im = *impl_;
    // Pacer::mu and TtsWorker::mu are never held together
    pacer->chunk_queued(gen);
    bool rejected = false;
    {
        std::lock_guard<std::mutex> lk(im.mu);
        if (im.stopping) {
            rejected = true;
        } else {
            im.queue.push_back(Impl::Job{pacer, gen, std::move(cancel), voice, std::move(chunk), Clock::now()});
            im.stats.jobs++;
            im.cv.notify_one();
        }
    }
    if (rejected) {
        pacer->chunk_done(gen, false);   // shutdown: as stop() does for the jobs it drops
    }
}

bool TtsWorker::usable(const std::string & voice) const {
    return impl_->usable.count(voice) > 0;
}

std::string TtsWorker::resolve_voice(const std::string & voice) const {
    return impl_->resolve(voice);
}

TtsWorker::Stats TtsWorker::stats() const {
    std::lock_guard<std::mutex> lk(impl_->mu);
    return impl_->stats;
}

}  // namespace eb

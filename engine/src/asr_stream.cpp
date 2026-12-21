#include "asr_stream.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <exception>

namespace eb {

namespace {

// FNV-1a over 64-bit words plus a final mix; final() compares (hash, length) with the early PCM
uint64_t pcm_hash(const int16_t * pcm, size_t n) {
    const auto * b = reinterpret_cast<const uint8_t *>(pcm);
    const size_t nb = n * sizeof(int16_t);
    uint64_t h = 1469598103934665603ull;
    size_t i = 0;
    for (; i + 8 <= nb; i += 8) {
        uint64_t w;
        memcpy(&w, b + i, 8);
        h = (h ^ w) * 1099511628211ull;
    }
    for (; i < nb; i++) {
        h = (h ^ b[i]) * 1099511628211ull;
    }
    h ^= h >> 33;
    h *= 0xff51afd7ed558ccdull;
    h ^= h >> 33;
    return h;
}

double ms_between(std::chrono::steady_clock::time_point a, std::chrono::steady_clock::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
}

size_t draft_len_no_stop(const std::vector<int32_t> & t) {
    // AsrResult::tokens end with the stop token when the pass reached one
    return t.empty() ? 0 : t.size() - ((t.back() == 151643 || t.back() == 151645) ? 1 : 0);
}

}  // namespace

AsrStream::AsrStream(Asr & asr, const AsrStreamParams & params) : asr_(&asr), params_(params) {
    start();
}

AsrStream::AsrStream(std::unique_ptr<Asr> asr, const AsrStreamParams & params)
    : asr_(asr.get()), owned_(std::move(asr)), params_(params) {
    start();
}

void AsrStream::start() {
    worker_ = std::thread([this] { run(); });
}

AsrStream::~AsrStream() {
    {
        std::lock_guard<std::mutex> lk(mu_);
        stop_ = true;
        pending_.reset();
        final_jobs_.clear();
        cancel_flag_.store(true);
    }
    cv_work_.notify_all();
    cv_done_.notify_all();
    if (worker_.joinable()) {
        worker_.join();
    }
}

void AsrStream::set_partial_callback(PartialFn fn) {
    std::lock_guard<std::mutex> lk(mu_);
    on_partial_ = std::move(fn);
}

void AsrStream::set_early_callback(EarlyFn fn) {
    std::lock_guard<std::mutex> lk(mu_);
    on_early_ = std::move(fn);
}

void AsrStream::cancel_running(bool timed, bool finals_too) {
    if (running_ == Kind::None || cancel_flag_.load() || (!finals_too && finals_.count(running_id_))) {
        return;
    }
    cancel_flag_.store(true);
    if (timed) {
        cancel_timed_ = true;
        t_cancel_ = Clock::now();
    }
}

bool AsrStream::adopt_draft(const AsrResult & r, bool complete) {
    // a finished pass covers newer audio than any earlier draft; a cancelled one only if it got further
    if (!r.tokens.empty() && (complete || draft_len_no_stop(r.tokens) > draft_len_no_stop(draft_))) {
        draft_ = r.tokens;
        return true;
    }
    return false;
}

AsrStream::Job AsrStream::make_job(Kind kind, const int16_t * pcm, size_t n) {
    Job j;
    j.kind = kind;
    j.id = next_id_++;
    j.gen = gen_;
    j.pcm.assign(pcm, pcm + n);
    j.draft = draft_;  // replaced by the newest draft when the worker starts it (same segment)
    j.req = req_;
    j.t_queued = Clock::now();
    return j;
}

uint64_t AsrStream::begin(const AsrRequest & req) {
    uint64_t token;
    {
        std::lock_guard<std::mutex> lk(mu_);
        token = ++gen_;  // cancel() bumps gen_ too, so a token is retired by either
        req_ = req;
        req_.draft = nullptr;
        req_.fast = true;
        active_ = true;
        early_out_ = false;
        draft_.clear();
        last_partial_n_ = 0;
        pending_.reset();       // a queued partial or speculative pass of the previous segment
        cancel_running(false);  // ... or a running one; a pass a final() waits for is kept
        spec_ = Slot{};
        st_ = AsrStreamStats{};
    }
    cv_done_.notify_all();  // wait_idle(): a queued pass was dropped
    return token;
}

void AsrStream::audio(const int16_t * pcm, size_t n) {
    if (params_.partial_every_ms <= 0) {
        return;
    }
    const size_t every = (size_t) params_.partial_every_ms * 16, min_n = (size_t) std::max(0, params_.partial_min_ms) * 16;
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (stop_ || !active_ || early_out_ || n < min_n || n < last_partial_n_ + every ||
            running_ != Kind::None || pending_ || !final_jobs_.empty()) {
            return;
        }
        last_partial_n_ = n;
        pending_ = make_job(Kind::Partial, pcm, n);
    }
    cv_work_.notify_one();
}

uint64_t AsrStream::early(const int16_t * pcm, size_t n) {
    const uint64_t h = pcm_hash(pcm, n);
    uint64_t id = 0;
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (stop_) {
            return 0;
        }
        early_out_ = true;
        if ((spec_.live() || spec_.state == Slot::Done) && spec_.hash == h && spec_.n == n) {
            return spec_.job_id;  // this PCM is already being (or was) transcribed
        }
        // pre-empt: a queued pass is dropped, a running partial (or an outdated speculative pass) stops
        pending_.reset();
        cancel_running(false);
        Job j = make_job(Kind::Early, pcm, n);
        spec_ = Slot{};
        spec_.state = Slot::Queued;
        spec_.job_id = j.id;
        spec_.hash = h;
        spec_.n = n;
        st_.n_early++;
        id = j.id;
        pending_ = std::move(j);
    }
    cv_work_.notify_one();
    return id;
}

void AsrStream::resume() {
    {
        std::lock_guard<std::mutex> lk(mu_);
        early_out_ = false;
        switch (spec_.state) {
            case Slot::Queued:  // never started: nothing to stop
                if (pending_ && pending_->id == spec_.job_id) {
                    pending_.reset();
                }
                spec_.state = Slot::Cancelled;
                st_.n_early_cancelled++;
                break;
            case Slot::Running:  // the worker counts it (stopped, or finished first) and adopts its tokens
                cancel_running(true);
                resumed_id_ = spec_.job_id;
                spec_.state = Slot::Cancelled;
                break;
            case Slot::Done:
                st_.n_early_done_at_resume++;
                if (adopt_draft(spec_.res, true)) {
                    last_partial_n_ = std::max(last_partial_n_, spec_.n);
                }
                spec_.state = Slot::Cancelled;
                break;
            default:
                break;
        }
    }
    cv_done_.notify_all();  // wait_idle(): the queued speculative pass may have been dropped
}

bool AsrStream::final(const int16_t * pcm, size_t n, AsrResult & out, uint64_t segment) {
    const auto t0 = Clock::now();
    const uint64_t h = pcm_hash(pcm, n);
    std::unique_lock<std::mutex> lk(mu_);
    out = AsrResult{};
    out.cancelled = true;
    if (stop_ || (segment != 0 && segment != gen_)) {
        return false;  // stopping, or a retired segment: the current one is someone else's
    }
    active_ = false;
    early_out_ = false;
    const uint64_t gen = gen_;
    // until the pass of job `id` ends (true, its slot in s) or cancel() / the destructor drops it
    auto wait = [&](uint64_t id, Slot & s) {
        cv_done_.wait(lk, [&] {
            const auto it = finals_.find(id);
            return stop_ || it == finals_.end() || !it->second.live();
        });
        const auto it = finals_.find(id);
        const bool ended = !stop_ && it != finals_.end();
        if (ended) {
            s = it->second;
        }
        if (it != finals_.end()) {
            finals_.erase(it);
        }
        return ended;
    };
    auto finish = [&](const Slot & s, bool reused) {
        out = s.res;
        if (gen_ != gen) {
            return;  // the next segment has begun: st_ is its stats now
        }
        st_.final_done = true;
        st_.final_reused_early = reused;
        st_.final_draft_len = s.draft_len;
        st_.final_stats = s.st;
        st_.final_call_ms = ms_between(t0, Clock::now());
        if (reused) {
            st_.early_lead_ms = ms_between(s.t_end, t0);
        }
    };

    Slot s;
    if ((spec_.live() || spec_.state == Slot::Done) && spec_.hash == h && spec_.n == n) {
        // the speculative pass is this final's: owned by final() from here, so a begin() meanwhile keeps it
        const uint64_t id = spec_.job_id;
        finals_[id] = spec_;
        if (params_.use_stream_priority && running_id_ == id) {
            // Promote an in-flight speculative pass to ASR-final hardware CUDA priority immediately.
            active_prio_.store(params_.prio_final, std::memory_order_relaxed);
        }
        if (pending_ && pending_->id == id) {
            final_jobs_.push_back(std::move(*pending_));
            pending_.reset();
        }
        if (!wait(id, s)) {
            return false;
        }
        if (s.state == Slot::Done) {
            finish(s, true);
            return true;
        }
        if (gen_ != gen) {
            return false;  // the speculative pass failed, and the next segment has begun
        }
        // the speculative pass failed: run the final pass below
    } else if (spec_.state == Slot::Done) {
        adopt_draft(spec_.res, true);  // newer than the partials (a different PCM: should not happen without resume)
    }

    pending_.reset();
    cancel_running(false);  // a partial on older audio, or an outdated speculative pass
    Job j = make_job(Kind::Final, pcm, n);
    const uint64_t id = j.id;
    Slot & f = finals_[id];
    f.state = Slot::Queued;
    f.job_id = id;
    f.hash = h;
    f.n = n;
    final_jobs_.push_back(std::move(j));
    cv_work_.notify_one();
    if (!wait(id, s)) {
        return false;
    }
    finish(s, false);
    return s.state == Slot::Done;
}

void AsrStream::cancel() {
    {
        std::lock_guard<std::mutex> lk(mu_);
        gen_++;
        active_ = false;
        early_out_ = false;
        pending_.reset();
        final_jobs_.clear();
        finals_.clear();  // every final() in flight returns cancelled
        cancel_running(false, true);
        spec_ = Slot{};
        draft_.clear();
        last_partial_n_ = 0;
    }
    cv_done_.notify_all();
}

AsrStreamStats AsrStream::stats() const {
    std::lock_guard<std::mutex> lk(mu_);
    return st_;
}

void AsrStream::wait_idle() {
    std::unique_lock<std::mutex> lk(mu_);
    cv_done_.wait(lk, [&] { return stop_ || (running_ == Kind::None && !pending_ && final_jobs_.empty()); });
}

void AsrStream::run() {
    for (;;) {
        Job job;
        {
            std::unique_lock<std::mutex> lk(mu_);
            cv_work_.wait(lk, [&] { return stop_ || !final_jobs_.empty() || pending_.has_value(); });
            if (stop_) {
                break;
            }
            if (!final_jobs_.empty()) {  // a final() waits for it: before any pass of a later segment
                job = std::move(final_jobs_.front());
                final_jobs_.pop_front();
            } else {
                job = std::move(*pending_);
                pending_.reset();
            }
            if (job.gen == gen_) {
                job.draft = draft_;  // a pass that finished after this job was queued has the newer draft
            }
            running_ = job.kind;
            running_id_ = job.id;
            cancel_flag_.store(false);
            cancel_timed_ = false;
            const auto fit = finals_.find(job.id);
            if (fit != finals_.end()) {
                fit->second.state = Slot::Running;
                fit->second.draft_len = (int) job.draft.size();
            }
            if (params_.use_stream_priority) {
                const bool high = (job.kind == Kind::Final) || (fit != finals_.end());
                active_prio_.store(high ? params_.prio_final : params_.prio_speculative, std::memory_order_relaxed);
            }
            if (job.kind == Kind::Early && spec_.job_id == job.id) {
                spec_.state = Slot::Running;
                spec_.draft_len = (int) job.draft.size();
            }
            if (job.kind != Kind::Partial && job.gen == gen_) {
                st_.start_delay_ms.push_back(ms_between(job.t_queued, Clock::now()));
            }
        }

        AsrRequest req = job.req;
        req.fast = true;
        req.draft = job.draft.empty() ? nullptr : &job.draft;
        if (job.kind == Kind::Partial) {
            req.tie_margin = 0;  // a draft only: no tie guard (early and final passes keep the segment's)
        }
        AsrResult res;
        AsrStats ast;
        const auto ts = Clock::now();
        bool ok = false;
        if (!job.pcm.empty()) {
            // review F4: an exception (bad_alloc / length_error from the PCM, mel or draft buffers) must
            // not end this thread, and with it the process: the pass fails, so a final() returns failed
            // and the session sends its ASR error
            bool threw = true;
            try {
                const std::atomic<int32_t> * prio_ptr = params_.use_stream_priority ? &active_prio_ : nullptr;
                ok = asr_->transcribe(job.pcm.data(), job.pcm.size(), req, res, &ast, &cancel_flag_, nullptr, prio_ptr);
                threw = false;
            } catch (const std::exception & e) {
                fprintf(stderr, "AsrStream: transcribe threw: %s\n", e.what());
            } catch (...) {
                fprintf(stderr, "AsrStream: transcribe threw a non-std exception\n");
            }
            if (threw) {
                res = AsrResult{};  // a partial result is no draft
                ast = AsrStats{};
            }
        }
        const auto te = Clock::now();
        const bool complete = ok && !res.cancelled;

        PartialFn cb;
        EarlyFn ecb;
        {
            std::lock_guard<std::mutex> lk(mu_);
            cancel_flag_.store(false);
            const auto fit = finals_.find(job.id);
            if (fit != finals_.end() && !stop_) {  // a final pass, or the speculative pass a final() took over
                fit->second.state = !ok ? Slot::Failed : res.cancelled ? Slot::Cancelled : Slot::Done;
                fit->second.res = res;
                fit->second.st = ast;
                fit->second.t_end = te;
            }
            if (job.gen == gen_ && !stop_) {
                st_.n_tie_reruns += ast.tie_rerun;
                switch (job.kind) {
                    case Kind::Partial:
                        if (complete) {
                            draft_ = res.tokens;
                            st_.n_partial++;
                            st_.partial_ms.push_back(ms_between(ts, te));
                            cb = on_partial_;
                        } else {
                            st_.n_partial_cancelled++;
                            adopt_draft(res, false);  // pre-empted after its verify: its tokens may still be the best draft
                        }
                        break;
                    case Kind::Early:
                        if (spec_.job_id == job.id && spec_.state == Slot::Running) {
                            spec_.state = !ok ? Slot::Failed : res.cancelled ? Slot::Cancelled : Slot::Done;
                            spec_.res = res;
                            spec_.st = ast;
                            spec_.t_end = te;
                            // the early result goes out only when no final() owns the pass: a final()
                            // that took it over returns the same result to its own caller
                            if (spec_.state == Slot::Done && fit == finals_.end()) {
                                ecb = on_early_;
                            }
                        } else if (fit == finals_.end()) {  // resumed (or replaced by a newer early): its tokens are a draft
                            if (job.id == resumed_id_) {
                                // a cancellation only if the flag stopped it: resume() may land after the pass
                                // ended but before the worker took mu_ again
                                if (res.cancelled) {
                                    st_.n_early_cancelled++;
                                    if (cancel_timed_) {
                                        st_.cancel_ms.push_back(ms_between(t_cancel_, te));
                                    }
                                } else if (ok) {
                                    st_.n_early_done_at_resume++;
                                }
                            }
                            if (adopt_draft(res, complete)) {
                                last_partial_n_ = std::max(last_partial_n_, job.pcm.size());
                            }
                        }
                        break;
                    case Kind::Final:
                    case Kind::None:
                        break;
                }
            }
            cancel_timed_ = false;
            if (!cb && !ecb) {
                running_ = Kind::None;
                running_id_ = 0;
            }
        }
        if (cb || ecb) {
            // still "running" for audio() and wait_idle(); an early()/final() meanwhile only queues.
            // A throwing callback must not end the worker (or the process): log and go on.
            try {
                if (cb) {
                    cb(res.text, res.tokens);
                } else {
                    ecb(job.id, res);
                }
            } catch (const std::exception & e) {
                fprintf(stderr, "AsrStream: %s callback threw: %s\n", cb ? "partial" : "early", e.what());
            } catch (...) {
                fprintf(stderr, "AsrStream: %s callback threw a non-std exception\n", cb ? "partial" : "early");
            }
            std::lock_guard<std::mutex> lk(mu_);
            running_ = Kind::None;
            running_id_ = 0;
        }
        cv_done_.notify_all();
    }
}

}  // namespace eb

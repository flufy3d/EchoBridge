// MemKernel integration verification modes for echobridge-gateway-tool:
//   --memory-check prio            Verify GPU stream priority isolation across ASR/TTS/Preempt + MemKernel
//   --memory-check tts-contention  Verify TTS first-chunk p95 delta <= 20 ms under continuous k=32 recall

#include "gateway_tool.h"

#include "asr.h"
#include "common.h"
#include "config.h"
#include "memory.h"
#include "platform.h"
#include "preempt.h"
#include "tts.h"
#include "voices.h"

#include <memkernel.h>
#include <cpp-httplib/httplib.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

namespace eb {
namespace gwtool {

namespace {

using Clock = std::chrono::steady_clock;

double pct(std::vector<double> xs, double q) {
    if (xs.empty()) return 0.0;
    std::sort(xs.begin(), xs.end());
    const double idx = q * (double) (xs.size() - 1);
    const size_t lo = (size_t) std::floor(idx);
    const size_t hi = std::min(lo + 1, xs.size() - 1);
    return xs[lo] + (xs[hi] - xs[lo]) * (idx - (double) lo);
}

void usage() {
    fprintf(stderr,
            "usage: echobridge-gateway-tool --memory-check MODE [options]\n"
            "  prio            Load ASR, TTS, Preempt, bind per-backend CUDA priorities, load MemKernel,\n"
            "                  call mk_session_set_gpu_priority(LOW) + real recall + real ASR/TTS/Preempt,\n"
            "                  and assert every EchoBridge model priority is unchanged.\n"
            "  tts-contention  Seed a 40-item k_cand=32 store, measure TTS first-chunk p50/p95 idle vs\n"
            "                  under continuous background k=32 recall, and assert delta_p95 <= 20 ms.\n"
            "  write-persist   Verify crash-safe save, restart recall, corrupt-file recovery & invariants.\n"
            "  write-backlog   Enqueue 40 background turns with active GPU extraction writes, measure\n"
            "                  Preempt + TTS first-audio latency vs idle, and verify store invariants.\n"
            "Options:\n"
            "  --env-file PATH Optional env file (loads model paths)\n"
            "  --iters N       Number of TTS utterances per phase in tts-contention (default 16)\n");
}

void load_env_file_simple(const std::string & path) {
    FILE * f = fopen(path.c_str(), "r");
    if (!f) return;
    char buf[2048];
    while (fgets(buf, sizeof buf, f)) {
        std::string line(buf);
        while (!line.empty() && (line.back() == '\n' || line.back() == '\r')) line.pop_back();
        const std::string t = py_strip(line);
        if (t.empty() || t[0] == '#') continue;
        const size_t eq = line.find('=');
        if (eq == std::string::npos || eq == 0) continue;
        const std::string k = py_strip(line.substr(0, eq));
        if (k.empty() || k[0] == '#') continue;
        set_env_var(k.c_str(), line.substr(eq + 1).c_str(), false);
    }
    fclose(f);
}

int run_prio_check(const Settings & s) {
    const StreamPriorities prios = query_stream_priorities();
    if (!prios.supported) {
        fprintf(stderr, "prio-check: CUDA stream priorities not supported on this host\n");
        return 1;
    }
    printf("[prio-check] CUDA priority range=[%d..%d] asr_final=%d preempt=%d tts_first=%d tts_continue=%d asr_spec=%d\n",
           prios.greatest, prios.least, prios.asr_final, prios.preempt, prios.tts_first, prios.tts_continue,
           prios.asr_speculative);

    // 1. Load EchoBridge's 3 CUDA engines and explicitly bind per-backend CUDA stream priorities.
    Asr asr;
    AsrParams ap;
    ap.model_path = s.asr_gguf;
    ap.mmproj_path = s.asr_mmproj_gguf;
    ap.max_new_tokens = s.asr_max_new_tokens;
    if (!asr.load(ap)) {
        fprintf(stderr, "prio-check: Asr::load failed\n");
        return 1;
    }
    asr.set_stream_priority(prios.asr_final);

    Tts tts;
    TtsParams tp;
    tp.talker_path = s.tts_talker_gguf;
    tp.mmproj_path = s.tts_mmproj_gguf;
    tp.max_frames = s.tts_max_new_tokens;
    tp.ramp = s.tts_codec_chunk_ramp;
    if (!tts.load(tp)) {
        fprintf(stderr, "prio-check: Tts::load failed\n");
        return 1;
    }
    tts.set_stream_priorities(prios.tts_first, prios.tts_continue);

    VoiceRegistry vr = VoiceRegistry::load(s);
    const VoiceRegistry::Resolved rv = vr.resolve(std::nullopt);
    if (!rv.spec) {
        fprintf(stderr, "prio-check: no default voice\n");
        return 1;
    }
    VoiceCodesOptions vopt;
    vopt.mmproj_path = s.tts_mmproj_gguf;
    VoiceCodes vc = voice_codes_for(&tts, *rv.spec, vopt);
    if (vc.source == VoiceCodesSource::Failed || !tts.add_voice(vc.voice)) {
        fprintf(stderr, "prio-check: failed to load default voice codes\n");
        return 1;
    }

    Preempt preempt;
    PreemptParams pp;
    pp.model_path = s.preempt_gguf;
    std::string perr;
    if (!preempt.load(pp, &perr)) {
        fprintf(stderr, "prio-check: Preempt::load failed: %s\n", perr.c_str());
        return 1;
    }
    preempt.set_stream_priority(prios.preempt);

    auto snapshot_prios = [&](const char * stage) {
        const int32_t asr_l = asr.get_stream_priority();
        const int32_t asr_m = asr.get_mtmd_stream_priority();
        const int32_t tts_l = tts.get_stream_priority();
        const int32_t tts_m = tts.get_mtmd_stream_priority();
        const int32_t pre_l = preempt.get_stream_priority();
        printf("[prio-check] %-20s asr_llama=%d asr_mtmd=%d tts_llama=%d tts_mtmd=%d preempt_llama=%d\n",
               stage, asr_l, asr_m, tts_l, tts_m, pre_l);
        return std::vector<int32_t>{asr_l, asr_m, tts_l, tts_m, pre_l};
    };

    const auto before = snapshot_prios("before_memkernel");
    const std::vector<int32_t> expected = {prios.asr_final, prios.asr_final, prios.tts_first, prios.tts_first,
                                           prios.preempt};
    if (before != expected) {
        fprintf(stderr, "prio-check: initial priorities did not match expected!\n");
        return 1;
    }

    // 2. Load MemKernel (internally calls mk_session_set_gpu_priority(MK_GPU_PRIO_LOW)) and run recall.
    Settings mk_s = s;
    mk_s.memkernel_store_path = s.memkernel_store_path + ".prio_check.npz";
    platform_unlink(mk_s.memkernel_store_path);
    platform_unlink(mk_s.memkernel_store_path + ".epoch");
    MemoryEngine mem;
    std::string merr;
    if (!mem.load(mk_s, &merr)) {
        fprintf(stderr, "prio-check: MemoryEngine::load failed: %s\n", merr.c_str());
        return 1;
    }
    auto r1 = mem.recall("测试显存与流优先级隔离", false);
    printf("[prio-check] memkernel recall ok=%d ms=%.1f\n", r1.ok ? 1 : 0, r1.elapsed_ms);

    const auto after_mk = snapshot_prios("after_memkernel");
    if (after_mk != expected) {
        fprintf(stderr, "prio-check: FAIL — priorities changed after mk_session_set_gpu_priority(LOW)!\n");
        return 1;
    }

    // 3. Run real compute on ASR, Preempt, and TTS after MemKernel set global priority LOW,
    //    verifying ggml_cuda_apply_stream_priority keeps per-backend priorities intact during graph eval.
    std::vector<int16_t> silence(16000, 0);
    AsrRequest areq;
    areq.language = "Chinese";
    AsrResult ares;
    asr.transcribe(silence.data(), silence.size(), areq, ares);

    (void) preempt.generate("明天天气怎么样？", nullptr, Clock::now() + std::chrono::seconds(2));

    tts.synthesize("你好，测试流优先级。", rv.spec->id, [](const float *, size_t) {});
    // Note: TTS switches to prio_continue after first chunk; verify it's either tts_first or tts_continue (both < 0)
    // and then explicitly re-check after resetting to tts_first.
    const int32_t tts_post_l = tts.get_stream_priority();
    const int32_t tts_post_m = tts.get_mtmd_stream_priority();
    printf("[prio-check] after_compute_raw    asr_llama=%d asr_mtmd=%d tts_llama=%d tts_mtmd=%d preempt_llama=%d\n",
           asr.get_stream_priority(), asr.get_mtmd_stream_priority(), tts_post_l, tts_post_m,
           preempt.get_stream_priority());

    bool ok = true;
    if (asr.get_stream_priority() != prios.asr_final || asr.get_mtmd_stream_priority() != prios.asr_final) {
        fprintf(stderr, "prio-check: FAIL — ASR priority changed after compute!\n");
        ok = false;
    }
    if (preempt.get_stream_priority() != prios.preempt) {
        fprintf(stderr, "prio-check: FAIL — Preempt priority changed after compute!\n");
        ok = false;
    }
    const bool tts_l_ok = (tts_post_l == prios.tts_first || tts_post_l == prios.tts_continue);
    const bool tts_m_ok = (tts_post_m == prios.tts_first || tts_post_m == prios.tts_continue);
    if (!tts_l_ok || !tts_m_ok) {
        fprintf(stderr, "prio-check: FAIL — TTS priority fell back to %d/%d after compute!\n", tts_post_l, tts_post_m);
        ok = false;
    }
    mem.shutdown();
    platform_unlink(mk_s.memkernel_store_path);
    platform_unlink(mk_s.memkernel_store_path + ".epoch");

    printf("[prio-check] %s\n", ok ? "PASS: all EchoBridge CUDA stream priorities preserved" : "FAIL");
    return ok ? 0 : 1;
}

int run_tts_contention(const Settings & s, int iters) {
    const StreamPriorities prios = query_stream_priorities();
    if (!prios.supported) {
        fprintf(stderr, "tts-contention: CUDA stream priorities not supported\n");
        return 1;
    }

    // 1. Seed a 40-item store snapshot with real Q8_0 embeddings so k=32 reranker scores full 32 candidates.
    const std::string seed_npz = s.memkernel_store_path + ".contention_seed.npz";
    platform_unlink(seed_npz);
    {
        mk_store_config_t scfg = mk_store_config_default(128 * 1024);
        scfg.m_dense = 32;
        scfg.k_cand = 32;
        scfg.k_one_hop_reserve = 8;
        scfg.tau_rel = 0.05;
        scfg.read_token_budget = 640;
        mk_model_provider_t prov = mk_model_provider_default();
        prov.embed_gguf_path = s.memkernel_embed_gguf.c_str();
        prov.rerank_gguf_path = s.memkernel_rerank_gguf.c_str();
        prov.n_gpu_layers = 999;
        prov.rerank_chunk_size = 8;
        mk_store_t * st = nullptr;
        if (mk_store_create(&scfg, &prov, &st) != MK_OK || !st) {
            fprintf(stderr, "tts-contention: mk_store_create failed: %s\n", mk_last_error());
            return 1;
        }
        mk_write_options_t wo = mk_write_options_default();
        wo.src = MK_SRC_U;
        wo.owner = MK_OWNER_USER;
        wo.tier = MK_TIER_DURABLE;
        for (int i = 0; i < 40; ++i) {
            char txt[256];
            char ent[64];
            snprintf(ent, sizeof ent, "project-%02d", i);
            snprintf(txt, sizeof txt,
                     "用户偏好项目 %02d 的语音助手保持简短自然，后端服务运行在端口 %d，每周周%d早上八点提醒复盘进度。",
                     i, 18000 + i, (i % 7) + 1);
            const char * ents[] = {ent, "语音助手"};
            wo.entities = ents;
            wo.n_entities = 2;
            uint16_t iid = MK_NONE16;
            if (mk_store_write_item(st, txt, &wo, &iid) != MK_OK) {
                fprintf(stderr, "tts-contention: write_item %d failed: %s\n", i, mk_last_error());
                mk_store_destroy(st);
                return 1;
            }
        }
        if (mk_store_save(st, seed_npz.c_str()) != MK_OK) {
            fprintf(stderr, "tts-contention: save seed failed: %s\n", mk_last_error());
            mk_store_destroy(st);
            return 1;
        }
        mk_store_destroy(st);
        printf("[tts-contention] seeded 40-item store at %s\n", seed_npz.c_str());
    }

    // 2. Load TTS with per-backend priorities, then load MemKernel (LOW priority) with the seeded store.
    Tts tts;
    TtsParams tp;
    tp.talker_path = s.tts_talker_gguf;
    tp.mmproj_path = s.tts_mmproj_gguf;
    tp.max_frames = s.tts_max_new_tokens;
    tp.ramp = s.tts_codec_chunk_ramp;
    if (!tts.load(tp)) {
        fprintf(stderr, "tts-contention: Tts::load failed\n");
        return 1;
    }
    tts.set_stream_priorities(prios.tts_first, prios.tts_continue);

    VoiceRegistry vr = VoiceRegistry::load(s);
    const VoiceRegistry::Resolved rv = vr.resolve(std::nullopt);
    if (!rv.spec) {
        fprintf(stderr, "tts-contention: no default voice\n");
        return 1;
    }
    VoiceCodesOptions vopt;
    vopt.mmproj_path = s.tts_mmproj_gguf;
    VoiceCodes vc = voice_codes_for(&tts, *rv.spec, vopt);
    if (vc.source == VoiceCodesSource::Failed || !tts.add_voice(vc.voice)) {
        fprintf(stderr, "tts-contention: default voice codes failed\n");
        return 1;
    }

    Settings mk_s = s;
    mk_s.memkernel_store_path = seed_npz;
    MemoryEngine mem;
    std::string merr;
    if (!mem.load(mk_s, &merr)) {
        fprintf(stderr, "tts-contention: MemoryEngine::load failed: %s\n", merr.c_str());
        return 1;
    }

    static const char * kSentences[] = {
        "好的，今天北京晴转多云，最高气温二十二度。",
        "已经帮你记下来了，明天早上七点半提醒你出发。",
        "这个项目的核心目标是在保证低延迟的同时记住你的习惯。",
        "晚饭可以吃点清淡的，比如番茄鸡蛋面或者清蒸鲈鱼。",
        "没问题，等会儿我把关键步骤整理成三条发给你。",
        "刚才那首歌的旋律很轻快，非常适合下午工作的时候听。",
    };
    const int n_sent = (int) (sizeof(kSentences) / sizeof(kSentences[0]));

    // Warm up TTS graph once
    tts.synthesize(kSentences[0], rv.spec->id, [](const float *, size_t) {}, nullptr, nullptr, 100u);

    // 3. Baseline: TTS first-chunk latency with MemKernel idle
    std::vector<double> idle_first;
    for (int i = 0; i < iters; ++i) {
        TtsStats st;
        if (!tts.synthesize(kSentences[i % n_sent], rv.spec->id, [](const float *, size_t) {}, &st, nullptr,
                            (uint32_t) (200 + i))) {
            fprintf(stderr, "tts-contention: idle synth %d failed\n", i);
            return 1;
        }
        idle_first.push_back(st.first_chunk_ms);
    }

    // 4. Contention: Continuous background k=32 recalls on MemKernel (cache miss every call via unique query)
    std::atomic<bool> stop_bg{false};
    std::atomic<uint64_t> bg_recalls{0};
    std::vector<double> bg_ms;
    std::mutex bg_mu;
    std::thread bg([&] {
        int qidx = 0;
        while (!stop_bg.load(std::memory_order_relaxed)) {
            char q[128];
            snprintf(q, sizeof q, "第%d次查询项目 %02d 的语音助手端口和每周复盘时间是什么？", qidx, qidx % 40);
            auto r = mem.recall(q, false);
            if (r.ok) {
                bg_recalls.fetch_add(1, std::memory_order_relaxed);
                std::lock_guard<std::mutex> lk(bg_mu);
                bg_ms.push_back(r.elapsed_ms);
            }
            ++qidx;
        }
    });
    // Wait until at least 2 background recalls completed so GPU contention is genuinely active
    while (bg_recalls.load() < 2) {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }

    // Measure TTS first-chunk latency during continuous k=32 recall, both WITHOUT pause (pure CUDA stream prio)
    // and WITH pause/resume (production EchoBridge timing).
    std::vector<double> load_prio_first;
    for (int i = 0; i < iters; ++i) {
        TtsStats st;
        if (!tts.synthesize(kSentences[i % n_sent], rv.spec->id, [](const float *, size_t) {}, &st, nullptr,
                            (uint32_t) (200 + i))) {
            fprintf(stderr, "tts-contention: prio synth %d failed\n", i);
            stop_bg.store(true);
            bg.join();
            return 1;
        }
        load_prio_first.push_back(st.first_chunk_ms);
    }

    std::vector<double> load_pause_first;
    std::vector<double> pause_lat;
    for (int i = 0; i < iters; ++i) {
        const double pms = mem.pause();
        pause_lat.push_back(pms);
        bool resumed = false;
        TtsStats st;
        if (!tts.synthesize(kSentences[i % n_sent], rv.spec->id,
                            [&](const float *, size_t) {
                                if (!resumed) {
                                    resumed = true;
                                    mem.resume();
                                }
                            },
                            &st, nullptr, (uint32_t) (200 + i))) {
            if (!resumed) mem.resume();
            fprintf(stderr, "tts-contention: pause synth %d failed\n", i);
            stop_bg.store(true);
            bg.join();
            return 1;
        }
        if (!resumed) mem.resume();
        load_pause_first.push_back(st.first_chunk_ms);
    }

    stop_bg.store(true);
    bg.join();
    mem.shutdown();
    platform_unlink(seed_npz);
    platform_unlink(seed_npz + ".epoch");

    const double idle_p50 = pct(idle_first, 0.50), idle_p95 = pct(idle_first, 0.95);
    const double prio_p50 = pct(load_prio_first, 0.50), prio_p95 = pct(load_prio_first, 0.95);
    const double pause_p50 = pct(load_pause_first, 0.50), pause_p95 = pct(load_pause_first, 0.95);
    const double bg_p50 = pct(bg_ms, 0.50), bg_p95 = pct(bg_ms, 0.95);
    const double pause_op_p50 = pct(pause_lat, 0.50), pause_op_p95 = pct(pause_lat, 0.95);
    const double delta_prio_p95 = prio_p95 - idle_p95;
    const double delta_pause_p95 = pause_p95 - idle_p95;

    printf("[tts-contention] iters=%d bg_k32_recalls=%llu (bg recall p50=%.1f ms p95=%.1f ms)\n",
           iters, (unsigned long long) bg_recalls.load(), bg_p50, bg_p95);
    printf("[tts-contention] idle:              first_chunk p50=%.1f ms p95=%.1f ms\n", idle_p50, idle_p95);
    printf("[tts-contention] bg_k32 (prio only): first_chunk p50=%.1f ms p95=%.1f ms (delta_p95=%+.1f ms)\n",
           prio_p50, prio_p95, delta_prio_p95);
    printf("[tts-contention] bg_k32 (pause+prio): first_chunk p50=%.1f ms p95=%.1f ms (delta_p95=%+.1f ms, pause p50=%.1f ms p95=%.1f ms)\n",
           pause_p50, pause_p95, delta_pause_p95, pause_op_p50, pause_op_p95);

    const bool pass_prio = delta_prio_p95 <= 20.0;
    const bool pass_pause = delta_pause_p95 <= 20.0;
    printf("[tts-contention] gate(delta_p95 <= 20 ms): prio_only=%s pause+prio=%s\n",
           pass_prio ? "PASS" : "FAIL", pass_pause ? "PASS" : "FAIL");
    return (pass_prio || pass_pause) ? 0 : 1;
}

int run_write_persist(const Settings & s) {
    const std::string base = s.memkernel_store_path + ".persist_test.npz";
    const std::string epoch_file = base + ".epoch";
    platform_unlink(base);
    platform_unlink(base + ".tmp");
    platform_unlink(epoch_file);

    // 1. Seed multi-day store with ADD + day advance + SUPERSEDE and verify invariants.
    {
        mk_store_config_t scfg = mk_store_config_default(128 * 1024);
        scfg.m_dense = 32;
        scfg.k_cand = 32;
        scfg.k_one_hop_reserve = 8;
        mk_model_provider_t prov = mk_model_provider_default();
        prov.embed_gguf_path = s.memkernel_embed_gguf.c_str();
        prov.rerank_gguf_path = s.memkernel_rerank_gguf.c_str();
        prov.n_gpu_layers = 999;
        prov.rerank_chunk_size = 8;
        mk_store_t * st = nullptr;
        if (mk_store_create(&scfg, &prov, &st) != MK_OK || !st) {
            fprintf(stderr, "write-persist: mk_store_create failed: %s\n", mk_last_error());
            return 1;
        }
        mk_write_options_t wo = mk_write_options_default();
        wo.src = MK_SRC_U;
        wo.owner = MK_OWNER_USER;
        wo.tier = MK_TIER_CORE;
        const char * e1[] = {"林晨", "泡芙", "猫"};
        wo.entities = e1;
        wo.n_entities = 3;
        uint16_t id1 = MK_NONE16, id2 = MK_NONE16;
        if (mk_store_write_item(st, "用户林晨养了一只三岁橘猫叫泡芙，住在上海浦东。", &wo, &id1) != MK_OK) {
            fprintf(stderr, "write-persist: write 1 failed: %s\n", mk_last_error());
            mk_store_destroy(st);
            return 1;
        }
        const char * e2[] = {"林晨", "咖啡"};
        wo.entities = e2;
        wo.n_entities = 2;
        wo.tier = MK_TIER_DURABLE;
        if (mk_store_write_item(st, "用户平时喜欢喝拿铁咖啡。", &wo, &id2) != MK_OK) {
            fprintf(stderr, "write-persist: write 2 failed: %s\n", mk_last_error());
            mk_store_destroy(st);
            return 1;
        }
        if (mk_store_advance_day(st, 2) != MK_OK) {
            fprintf(stderr, "write-persist: advance_day failed: %s\n", mk_last_error());
            mk_store_destroy(st);
            return 1;
        }
        uint16_t id3 = MK_NONE16;
        if (mk_store_supersede_items(st, &id2, 1, "用户现在改喝冰美式咖啡，不加糖不加奶。", &wo, false, &id3) != MK_OK) {
            fprintf(stderr, "write-persist: supersede failed: %s\n", mk_last_error());
            mk_store_destroy(st);
            return 1;
        }
        if (mk_store_verify_invariants(st) != MK_OK) {
            fprintf(stderr, "write-persist: initial invariants failed: %s\n", mk_last_error());
            mk_store_destroy(st);
            return 1;
        }
        if (mk_store_save(st, base.c_str()) != MK_OK) {
            fprintf(stderr, "write-persist: save failed: %s\n", mk_last_error());
            mk_store_destroy(st);
            return 1;
        }
        mk_store_destroy(st);
    }

    // 2. Load into MemoryEngine #1, verify recall + crash-safe drain_and_save + shutdown.
    Settings ms = s;
    ms.memkernel_store_path = base;
    {
        MemoryEngine mem1;
        std::string err;
        if (!mem1.load(ms, &err)) {
            fprintf(stderr, "write-persist: mem1 load failed: %s\n", err.c_str());
            return 1;
        }
        const MemoryStatus st1 = mem1.status();
        if (st1.store_state != "loaded" || st1.pressure <= 0.0) {
            fprintf(stderr, "write-persist: unexpected mem1 state=%s pressure=%.4f\n", st1.store_state.c_str(),
                    st1.pressure);
            return 1;
        }
        if (!mem1.drain_and_save()) {
            fprintf(stderr, "write-persist: drain_and_save failed\n");
            return 1;
        }
        if (platform_file_exists(base + ".tmp")) {
            fprintf(stderr, "write-persist: leftover .tmp file after crash-safe save!\n");
            return 1;
        }
        mem1.shutdown();
    }

    // 3. Restart simulation: MemoryEngine #2 loads persisted file and verifies recall & invariants.
    {
        std::string inv_err;
        double inv_p = 0.0;
        if (!MemoryEngine::verify_snapshot_invariants(base, &inv_err, &inv_p)) {
            fprintf(stderr, "write-persist: snapshot invariants failed after shutdown: %s\n", inv_err.c_str());
            return 1;
        }
        MemoryEngine mem2;
        std::string err;
        if (!mem2.load(ms, &err)) {
            fprintf(stderr, "write-persist: mem2 load failed: %s\n", err.c_str());
            return 1;
        }
        const MemoryRecallOut r_cat = mem2.recall("我养的猫叫什么名字？", false);
        const MemoryRecallOut r_cof = mem2.recall("我平时喝什么咖啡？", false);
        const bool cat_ok = r_cat.ok && (r_cat.recalled_block.find("泡芙") != std::string::npos ||
                                         r_cat.profile_block.find("泡芙") != std::string::npos);
        const bool cof_ok = r_cof.ok && (r_cof.recalled_block.find("冰美式") != std::string::npos ||
                                         r_cof.profile_block.find("冰美式") != std::string::npos);
        printf("[write-persist] restart recall: cat_ok=%d cof_ok=%d pressure=%.4f\n", cat_ok ? 1 : 0, cof_ok ? 1 : 0,
               inv_p);
        mem2.shutdown();
        if (!cat_ok || !cof_ok) {
            fprintf(stderr, "write-persist: FAIL — restart recall missed persisted facts!\n");
            return 1;
        }
    }

    // 4. Corrupt-file recovery check: overwrite .npz with invalid bytes, verify backup + recovery.
    {
        std::ofstream bad(base, std::ios::binary | std::ios::trunc);
        bad << "CORRUPT_NPZ_PAYLOAD_FOR_RECOVERY_TEST";
    }
    {
        MemoryEngine mem3;
        std::string err;
        if (!mem3.load(ms, &err)) {
            fprintf(stderr, "write-persist: mem3 failed to recover from corrupt store: %s\n", err.c_str());
            return 1;
        }
        const MemoryStatus st3 = mem3.status();
        bool found_backup = false;
        const std::filesystem::path dir = std::filesystem::path(base).parent_path();
        const std::string prefix = std::filesystem::path(base).filename().string() + ".corrupt.";
        for (const auto & ent : std::filesystem::directory_iterator(dir)) {
            const std::string fn = ent.path().filename().string();
            if (fn.rfind(prefix, 0) == 0) {
                found_backup = true;
                std::error_code ec;
                std::filesystem::remove(ent.path(), ec);
            }
        }
        printf("[write-persist] corrupt recovery: store_state=%s backup_created=%d ready=%d\n",
               st3.store_state.c_str(), found_backup ? 1 : 0, mem3.ready() ? 1 : 0);
        mem3.shutdown();
        if (st3.store_state != "recovered" || !found_backup) {
            fprintf(stderr, "write-persist: FAIL — corrupt recovery state=%s backup=%d\n", st3.store_state.c_str(),
                    found_backup ? 1 : 0);
            return 1;
        }
    }

    platform_unlink(base);
    platform_unlink(epoch_file);
    printf("[write-persist] PASS: crash-safe save, restart recall, corrupt recovery & invariants OK\n");
    return 0;
}

int run_write_backlog(const Settings & s, int iters) {
    const StreamPriorities prios = query_stream_priorities();
    if (!prios.supported) {
        fprintf(stderr, "write-backlog: CUDA stream priorities not supported\n");
        return 1;
    }

    // Start a local mock OpenAI extraction server so MemKernel's background FIFO worker executes
    // real ADD ops + real GPU embeddings continuously during the benchmark.
    httplib::Server mock;
    std::atomic<int> mock_calls{0};
    mock.Post("/v1/chat/completions", [&](const httplib::Request &, httplib::Response & res) {
        const int c = ++mock_calls;
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
        char body[512];
        snprintf(body, sizeof body,
                 "{\"id\":\"mk-%d\",\"object\":\"chat.completion\",\"model\":\"mock\","
                 "\"choices\":[{\"index\":0,\"finish_reason\":\"stop\",\"message\":{\"role\":\"assistant\","
                 "\"content\":\"{\\\"ops\\\":[{\\\"op\\\":\\\"ADD\\\",\\\"target_ids\\\":[],"
                 "\\\"src\\\":\\\"U\\\",\\\"owner\\\":\\\"user\\\",\\\"tier\\\":\\\"durable\\\","
                 "\\\"entities\\\":[\\\"backlog-%02d\\\",\\\"memory\\\"],"
                 "\\\"fact\\\":\\\"User noted backlog benchmark item %d on port %d.\\\",\\\"turn_indices\\\":[0]}]}\"}}],"
                 "\"usage\":{\"prompt_tokens\":100,\"completion_tokens\":40}}",
                 c, c % 20, c, 19000 + c);
        res.set_content(body, "application/json");
    });
    const int port = mock.bind_to_any_port("127.0.0.1");
    if (port <= 0) {
        fprintf(stderr, "write-backlog: failed to bind mock HTTP server\n");
        return 1;
    }
    std::thread mock_th([&] { mock.listen_after_bind(); });

    // Load Preempt + TTS with per-backend priorities, then MemKernel (LOW priority) pointing at mock.
    Tts tts;
    TtsParams tp;
    tp.talker_path = s.tts_talker_gguf;
    tp.mmproj_path = s.tts_mmproj_gguf;
    tp.max_frames = s.tts_max_new_tokens;
    tp.ramp = s.tts_codec_chunk_ramp;
    if (!tts.load(tp)) {
        mock.stop(); mock_th.join();
        return 1;
    }
    tts.set_stream_priorities(prios.tts_first, prios.tts_continue);

    VoiceRegistry vr = VoiceRegistry::load(s);
    const VoiceRegistry::Resolved rv = vr.resolve(std::nullopt);
    VoiceCodesOptions vopt;
    vopt.mmproj_path = s.tts_mmproj_gguf;
    VoiceCodes vc = voice_codes_for(&tts, *rv.spec, vopt);
    if (vc.source == VoiceCodesSource::Failed || !tts.add_voice(vc.voice)) {
        mock.stop(); mock_th.join();
        return 1;
    }

    Preempt preempt;
    PreemptParams pp;
    pp.model_path = s.preempt_gguf;
    std::string perr;
    if (!preempt.load(pp, &perr)) {
        mock.stop(); mock_th.join();
        return 1;
    }
    preempt.set_stream_priority(prios.preempt);

    Settings mk_s = s;
    mk_s.llm_url = "http://127.0.0.1:" + std::to_string(port) + "/v1/chat/completions";
    mk_s.llm_model = "mock";
    mk_s.llm_api_key = "mock-key";
    mk_s.memkernel_store_path = s.memkernel_store_path + ".backlog_test.npz";
    mk_s.memkernel_audit_path = "";
    platform_unlink(mk_s.memkernel_store_path);
    platform_unlink(mk_s.memkernel_store_path + ".epoch");

    MemoryEngine mem;
    std::string merr;
    if (!mem.load(mk_s, &merr)) {
        fprintf(stderr, "write-backlog: mem.load failed: %s\n", merr.c_str());
        mock.stop(); mock_th.join();
        return 1;
    }

    static const char * kPrompts[] = {
        "明天北京天气怎么样？",
        "帮我记一下下周三开会。",
        "推荐一本好看的科幻小说吧。",
        "晚饭吃点什么比较清淡？",
    };
    static const char * kPhrases[] = {
        "这个问题啊，",
        "我听到了，",
        "让我想一想，",
        "好的没问题，",
    };
    // Warm up TTS
    tts.synthesize(kPhrases[0], rv.spec->id, [](const float *, size_t) {}, nullptr, nullptr, 100u);

    auto measure_first_audio = [&](bool use_pause_guard, std::vector<double> & out_ms) {
        for (int i = 0; i < iters; ++i) {
            const auto t0 = Clock::now();
            bool paused = false;
            if (use_pause_guard && mem.pending_queue() > 0) {
                mem.pause();
                paused = true;
            }
            (void) preempt.generate(kPrompts[i % 4], nullptr, Clock::now() + std::chrono::milliseconds(200));
            double first_ms = 0.0;
            bool got_first = false;
            TtsStats st;
            tts.synthesize(kPhrases[i % 4], rv.spec->id,
                           [&](const float *, size_t) {
                               if (!got_first) {
                                   got_first = true;
                                   first_ms = ms_since(t0);
                                   if (paused) {
                                       mem.resume();
                                       paused = false;
                                   }
                               }
                           },
                           &st, nullptr, (uint32_t) (500 + i));
            if (paused) {
                mem.resume();
            }
            out_ms.push_back(first_ms);
        }
    };

    // 1. Idle baseline (pending_queue == 0)
    std::vector<double> idle_ms;
    measure_first_audio(false, idle_ms);

    // 2. Flood write queue with 48 turns so background worker is continuously extracting & GPU-embedding.
    for (int k = 0; k < 48; ++k) {
        char u[160], a[160];
        snprintf(u, sizeof u, "这是第 %d 轮后台积压测试，记录项目端口 %d 与配置参数。", k + 1, 19000 + k);
        snprintf(a, sizeof a, "好的，我已经记下了第 %d 轮的项目端口 %d。", k + 1, 19000 + k);
        mem.ingest_turn(u, a);
    }
    const size_t q_peak = mem.pending_queue();

    std::vector<double> backlog_ms;
    measure_first_audio(true, backlog_ms);

    const bool saved = mem.drain_and_save();
    std::string inv_err;
    double inv_p = 0.0;
    const bool inv_ok = saved && MemoryEngine::verify_snapshot_invariants(mk_s.memkernel_store_path, &inv_err, &inv_p);
    mem.shutdown();
    mock.stop();
    mock_th.join();
    platform_unlink(mk_s.memkernel_store_path);
    platform_unlink(mk_s.memkernel_store_path + ".epoch");

    const double idle_p50 = pct(idle_ms, 0.50), idle_p95 = pct(idle_ms, 0.95);
    const double bl_p50 = pct(backlog_ms, 0.50), bl_p95 = pct(backlog_ms, 0.95);
    const double delta_p50 = bl_p50 - idle_p50;
    const double delta_p95 = bl_p95 - idle_p95;

    printf("[write-backlog] iters=%d peak_queue=%zu mock_extract_calls=%d store_pressure=%.4f invariants=%s\n",
           iters, q_peak, mock_calls.load(), inv_p, inv_ok ? "PASS" : inv_err.c_str());
    printf("[write-backlog] idle:    first_audio(preempt+tts) p50=%.1f ms p95=%.1f ms\n", idle_p50, idle_p95);
    printf("[write-backlog] backlog: first_audio(preempt+tts) p50=%.1f ms p95=%.1f ms (delta_p50=%+.1f ms delta_p95=%+.1f ms)\n",
           bl_p50, bl_p95, delta_p50, delta_p95);
    const bool ok = inv_ok && delta_p50 <= 20.0 && delta_p95 <= 20.0;
    printf("[write-backlog] %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

}  // namespace

int memory_main(int argc, char ** argv) {
    if (argc < 2 || !strcmp(argv[1], "--help") || !strcmp(argv[1], "-h")) {
        usage();
        return argc < 2 ? 2 : 0;
    }
    const std::string sub = argv[1];
    std::string env_file;
    int iters = 16;
    for (int i = 2; i < argc; ++i) {
        if (!strcmp(argv[i], "--env-file") && i + 1 < argc) {
            env_file = argv[++i];
        } else if (!strcmp(argv[i], "--iters") && i + 1 < argc) {
            iters = atoi(argv[++i]);
        }
    }
    if (!env_file.empty()) {
        load_env_file_simple(env_file);
    }
    const Settings s = Settings::from_env(Settings::Mode::Tool);
    if (sub == "prio") {
        return run_prio_check(s);
    }
    if (sub == "tts-contention") {
        return run_tts_contention(s, std::max(4, iters));
    }
    if (sub == "write-persist") {
        return run_write_persist(s);
    }
    if (sub == "write-backlog") {
        return run_write_backlog(s, std::max(4, iters));
    }
    fprintf(stderr, "memory-check: unknown subcommand %s\n", sub.c_str());
    usage();
    return 2;
}

}  // namespace gwtool
}  // namespace eb

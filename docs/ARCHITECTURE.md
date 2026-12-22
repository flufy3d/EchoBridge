# EchoBridge Architecture

EchoBridge is a self-hosted, **single-process C++/CUDA realtime voice AI engine** (`echobridge-server`) built on a custom [`flufy3d/llama.cpp`](https://github.com/flufy3d/llama.cpp) fork. It runs VAD, streaming ASR, local pre-emptive reply generation, cloud LLM streaming, and streaming cloned-voice TTS in one native binary on both **Windows** and **Linux**.

---

## 1. High-Level Topology

```text
Client ── WSS ──▶ Tailscale Serve (tailnet-only HTTPS/WSS, optional)
                     │ http://127.0.0.1:18787
                     ▼
        echobridge-server(.exe)  [single C++/CUDA process, ~5.30 GB VRAM]
          ├── Silero VAD v6.2.3   (CPU float64, 0 MiB VRAM)
          ├── Qwen3-ASR-0.6B      (Q8_0+Q8_0, CUDA prio -5 final / 0 spec, ~1,202 MiB)
          ├── Qwen3-0.6B Preempt  (Q4_K_M, CUDA prio -4, ~468 MiB, optional)
          ├── Qwen3-TTS-0.6B      (Q8_0+Q8_0, fused frame kernel + 12-frame Code2Wav,
          │                        CUDA prio -3 first / -2 continue, ~1,252 MiB)
          ├── MemKernel v1.0.0    (Qwen3-Embedding + Qwen3-Reranker Q8_0, k=32,
          │                        CUDA prio LOW + pause/resume, ~1,702 MiB)
          └── Cloud LLM Client    (OpenAI-compatible SSE + tool calls via cpp-httplib + OpenSSL 3)
```

---

## 2. Repository Layout

```text
EchoBridge/
├── config/                    # Example env & voice registry templates
│   ├── echobridge.example.env
│   └── voices.example.json
├── deploy/                    # Deployment scripts & service templates
│   ├── systemd/               # Linux / WSL2 single-process systemd units
│   ├── windows/               # Native Windows start, logon task, status, watchdog
│   ├── install.sh / uninstall.sh / status.sh / watchdog.sh / tailscale-serve.sh
├── docs/                      # Current documentation
│   ├── ARCHITECTURE.md        # Engine architecture, VRAM budget, fork, build (this file)
│   ├── MEMKERNEL.md           # MemKernel v1.0.0 long-term memory design & Phase 0–3 benchmarks
│   ├── PROTOCOL.md            # Realtime WebSocket & HTTP API contract
│   ├── DEPLOY.md              # Native Windows & Linux deployment & troubleshooting
│   └── VOICES.md              # Multi-voice registry & reference audio workflow
├── engine/                    # C++17 realtime engine
│   ├── CMakeLists.txt
│   ├── src/                   # Core & gateway library + echobridge-server
│   └── tools/                 # C++ benchmarks & unit test tools (not shipped in prod)
├── scripts/                   # Build, benchmark, GGUF conversion, voice authoring, QA
└── tests/
    └── blackbox/              # 276-test WebSocket/HTTP protocol black-box suite (pytest)
```

---

## 3. Engine Modules (`engine/src/`)

| File(s) | Library | Responsibility |
|---|---|---|
| `common.{h,cpp}` | `echobridge_core` | CUDA stream priority range query & 5-tier priority mapping |
| `asr.{h,cpp}`, `asr_stream.{h,cpp}`, `asr_text.{h,cpp}`, `asr_nfc_tables.inc` | `echobridge_core` | Qwen3-ASR-0.6B inference, speculative/final streaming (`AsrStream`), Unicode NFC & hotword context |
| `tts.{h,cpp}` | `echobridge_core` | Qwen3-TTS-0.6B talker + fused code predictor + 12-frame Code2Wav streaming |
| `wav.{h,cpp}` | `echobridge_core` | WAV I/O & PCM16 helpers |
| `platform.h` | `echobridge_gateway` | Win32 / POSIX portability (console signals, RSS, thread CPU time, file stat, UTF-8) |
| `config.{h,cpp}` | `echobridge_gateway` | Environment / `--env-file` parsing, secret-safe structured logging |
| `voices.{h,cpp}` | `echobridge_gateway` | `voices.json` registry loader, voice code cache & SHA-256 verification |
| `text.{h,cpp}`, `text_tables.inc` | `echobridge_gateway` | TTS text cleaning, sentence chunking, stop-command check, JSON frame parser, phrase deduplication |
| `vad.{h,cpp}` | `echobridge_gateway` | Silero VAD v6.2.3 (CPU float64 from GGUF), pre-roll, onset/endpointing, speculative lead |
| `preempt.{h,cpp}` | `echobridge_gateway` | Local Qwen3-0.6B pre-emptive short phrase generation & cancel |
| `memory.{h,cpp}` | `echobridge_gateway` | MemKernel v1.0.0 C11 ABI wrapper (`prefetch`/`recall`/`pause`/`resume`/`ingest_turn`, crash-safe `.npz` persistence, metrics, fault isolation) |
| `llm.{h,cpp}` | `echobridge_gateway` | OpenAI-compatible HTTPS SSE client (OpenSSL 3), reasoning filter, tool-call aggregation |
| `speech.{h,cpp}` | `echobridge_gateway` | 24 kHz 20 ms audio pacer, LRU TTS cache (with pinned greetings), generation-safe abort |
| `session.{h,cpp}` | `echobridge_gateway` | Single-session WebSocket turn state machine, barge-in cancel, preempt-to-cloud handoff, tool hops |
| `server.cpp` | `echobridge-server` | Main entry point, `--env-file`, HTTP endpoints (`/healthz`, `/readyz`, `/metrics`, `/voices`), WS upgrade, graceful shutdown |

### Developer Tools (`engine/tools/`)

- `echobridge-tts-bench` (`tools/tts_bench.cpp`): Standalone TTS first-chunk latency, RTF, cancel, and soak runner (pair with `scripts/tts_pop_check.py`).
- `echobridge-asr-bench` (`tools/asr_bench.cpp`): Standalone ASR benchmark, FLEURS CER runner (pair with `scripts/asr_cer.py`), and `--stream-selftest`.
- `echobridge-gateway-tool` (`tools/gateway_tool.cpp`, `gw_*.cpp`): C++ unit/stress driver for `--speech-check`, `--preempt-eval`, `--preempt-bench`, `--memory-check {prio,tts-contention,write-persist,write-backlog}`, `--voices-check`, `--json-check`, `--selftest`.

---

## 4. Models, VRAM Budget & CUDA Stream Priorities

All local models share one process, one `llama.cpp` build, and one CUDA context, with explicit fixed context/batch/output bounds so steady-state VRAM stays around 5.3 GiB on an 8 GiB GPU (≥ 2.6 GiB free headroom).

| Component | Model / Quant | Context / Buffer Bounds | Device | Typical VRAM |
|---|---|---|---|---:|
| VAD | `silero-vad-6.2.3-f32.gguf` | CPU float64 | CPU | 0 MiB |
| ASR | `qwen3asr-0.6b-text-q8_0.gguf` + `mmproj-q8_0.gguf` | `n_ctx=1536, n_batch=1536, n_outputs_max=97`, mtmd warmup=800 | CUDA | ~1,202 MiB |
| Preempt | `qwen3-0.6b-q4_k_m.gguf` | `n_ctx=512, n_batch=512, n_outputs_max=1` (disable with `ECHOBRIDGE_PREEMPT=0`) | CUDA | ~468 MiB |
| TTS | `qwen3tts-0.6b-talker-q8_0.gguf` + `mmproj-q8_0.gguf` | `n_ctx=2048, n_ubatch=128, n_outputs_max=1`, 12-frame Code2Wav sub-chunking | CUDA | ~1,252 MiB |
| MemKernel v1.0.0 | `qwen3-embedding-0.6b-q8_0.gguf` + `qwen3-reranker-0.6b-q8_0.gguf` | `voice_k32` (`capacity_kb=128, k_cand=32, reserve=8, max_items=14, rerank_chunk=8`), Option C | CUDA | ~1,702 MiB |
| **Total (whole-card `nvidia-smi.exe`)** | All models loaded + CUDA runtime + desktop overhead | — | RTX 3070 8 GiB | **~5,282–5,327 MiB** (≥ 2.6 GiB free) |

### Hardware CUDA Stream Priorities & Cooperative Pause

The `llama.cpp` fork exposes per-backend CUDA stream priorities (`cudaStreamCreateWithPriority` with cross-stream `cudaEvent_t` synchronization). EchoBridge explicitly binds every own CUDA model via `ggml_backend_cuda_set_backend_stream_priority` **before** calling `mk_session_set_gpu_priority(MK_GPU_PRIO_LOW)` so MemKernel cannot override EchoBridge streams. On RTX 3070 (`range = [-5..0]`, lower = higher priority):

| Priority | Tier | Purpose |
|---:|---|---|
| `-5` | `asr_final` | Final ASR transcription after endpoint (highest urgency; live-promoted on takeover) |
| `-4` | `preempt` | Local 0.6B pre-emptive phrase generation |
| `-3` | `tts_first` | First audible TTS chunk of a response |
| `-2` | `tts_continue` | Subsequent TTS chunks (demoted automatically after first chunk) |
| `0` | `asr_spec` / `memkernel` | Background speculative ASR and MemKernel (`MK_GPU_PRIO_LOW`), paired with `mk_session_pause`/`resume` around TTS first chunk |

---

## 5. Custom `llama.cpp` Fork Requirements

EchoBridge links shared libraries (`llama`, `mtmd`, `ggml`, `ggml-base`, `ggml-cpu`, `ggml-cuda`) from [`flufy3d/llama.cpp`](https://github.com/flufy3d/llama.cpp) (`master`), which adds:

- Qwen3-ASR and Qwen3-TTS architectures & GGUF converters (`convert_hf_to_gguf.py`).
- Custom CUDA kernels for fused Qwen3-TTS code-predictor frames (`QWEN3TTS_FRAME`) and top-k masking (`TOP_K_MASK`).
- Bounded mtmd warmup/sub-chunking (`qwen3tts_wav_chunk = 12`, `PROJECTOR_TYPE_QWEN3A` warmup `800`).
- Per-backend CUDA stream priority APIs (`ggml_backend_cuda_*_stream_priority*`, `llama_*_stream_priority*`, `mtmd_*_stream_priority`).
- Vendored `nlohmann/json` and `cpp-httplib` (compiled directly into `echobridge_gateway` with `CPPHTTPLIB_OPENSSL_SUPPORT`).

---

## 6. Reference Performance (RTX 3070 8 GiB, Native Windows)

| Metric | Measured |
|---|---:|
| Whole-card VRAM (`nvidia-smi.exe`) | **5,282–5,327 MiB** (≥ 2,682 MiB free on 8 GiB GPU) |
| Startup to `/readyz` | **8.5–11.9 s** (warm OS cache) |
| ASR final → first audio (30-turn live E2E, MemKernel read+write) | **47.0 ms p50** / 56.3 ms p95 (audible **93.2 ms p50**) |
| Voice barge-in cancel latency | **0.4 ms p50** / 0.7 ms max (0 stale frames) |
| MemKernel recall cache hit / latency (30-turn E2E) | **100.0% (35/35)** / **0.07 ms p50** |
| Cross-session voice memory accuracy (across restart) | **8/8 (100.0%)**, `mk_store_verify_invariants` PASS |
| TTS first chunk / RTF | **73.2–77.5 ms p50** / **0.172–0.185** (0 pops in 60 s soak) |
| FLEURS-100 Mandarin CER | **2.11%** (Q8_0+Q8_0) |
| 2-hour continuous FakeLLM soak | **815 turns, 40 reconnects, 0 errors, +27 MiB VRAM / +32.6 MB RSS drift, invariants PASS** |

---

## 7. Building & Testing

### Native Windows (MSVC 2022 + Ninja + CUDA 12.x + OpenSSL 3)

```powershell
# Builds llama.cpp fork + MemKernel v1.0.0 (linked to same llama.cpp) + EchoBridge engine:
powershell -ExecutionPolicy Bypass -File scripts\build_windows.ps1 -Jobs 8
# Incremental engine-only rebuild (skip llama.cpp fork and MemKernel):
powershell -ExecutionPolicy Bypass -File scripts\build_windows.ps1 -SkipFork -SkipMemKernel -Jobs 8
```

### Linux / WSL2 (build on native ext4, never `/mnt/`)

```bash
cmake -S ~/src/llama.cpp -B ~/src/llama.cpp/build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86 \
  -DBUILD_SHARED_LIBS=ON -DLLAMA_BUILD_TOOLS=ON
cmake --build ~/src/llama.cpp/build --target llama mtmd ggml ggml-cuda ggml-cpu ggml-base -j$(nproc)

cmake -S ~/src/MemKernel/cpp -B ~/build/memkernel -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DLLAMA_CPP_DIR=~/src/llama.cpp -DLLAMA_CPP_BUILD_DIR=~/src/llama.cpp/build
cmake --build ~/build/memkernel --target memkernel test_capi -j$(nproc)

cmake -S engine -B ~/build/echobridge -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DLLAMA_CPP_DIR=~/src/llama.cpp -DLLAMA_CPP_BUILD_DIR=~/src/llama.cpp/build \
  -DMEMKERNEL_DIR=~/src/MemKernel -DMEMKERNEL_BUILD_DIR=~/build/memkernel
cmake --build ~/build/echobridge -j$(nproc)
```

### Verification Commands

```bash
# Protocol black-box suite (276 tests: 241 frozen + 22 preempt + 13 lookup)
ECHOBRIDGE_BB_CMD=~/build/echobridge/echobridge-server bash scripts/test_blackbox.sh

# 30-turn live LLM benchmark + 5 voice cancels
python scripts/bench_gateway.py --turns 30 --voice-cancels 5 --out var/bench/e2e_30.json

# Cross-session long-term voice memory acceptance test
python scripts/test_cross_session_memory.py

# Continuous soak test (FakeLLM + full engine + MemKernel invariants)
python scripts/soak_1h.py --cmd E:\Projects\EchoBridge\build\win\echobridge-server.exe \
  --env-file E:\EchoBridge\config\echobridge.env --duration-s 7200
```

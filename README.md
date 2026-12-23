# EchoBridge

**An open-source, self-hosted, single-process C++/CUDA realtime voice AI engine.**

EchoBridge runs streaming VAD, ASR, local pre-emptive reply, cloud LLM streaming,
and streaming cloned-voice TTS inside **one native C++ process** (`echobridge-server`),
exposing a Doubao-compatible Realtime WebSocket API on both **native Windows** and **Linux**.

Long-term memory comes from [**MemKernel**](https://github.com/flufy3d/MemKernel), our open-source
memory kernel for AI agents, running inside the same process.

---

## Architecture

```text
Client ── WSS ──▶ Tailscale Serve (optional, tailnet-only HTTPS/WSS)
                     │ http://127.0.0.1:18787
                     ▼
        echobridge-server(.exe)   [single C++/CUDA process, ~5.30 GB total GPU]
          ├── Silero VAD v6.2.3   (CPU float64, 0 MiB VRAM)
          ├── Qwen3-ASR-0.6B      (Q8_0+Q8_0, CUDA prio -5 final / 0 spec, 1,202 MiB)
          ├── Qwen3-0.6B Preempt  (Q4_K_M, CUDA prio -4, 468 MiB, optional)
          ├── Qwen3-TTS-0.6B      (Q8_0+Q8_0, fused frame kernel + 12-frame Code2Wav,
          │                        CUDA prio -3 first / -2 continue, 1,252 MiB)
          ├── MemKernel           (Qwen3-Embedding + Qwen3-Reranker Q8_0, k=32,
          │                        CUDA prio LOW + pause/resume, 1,702 MiB)
          └── Cloud LLM Client    (OpenAI-compatible SSE + tool calls via OpenSSL 3)
```

Python is used only for the protocol black-box test suite (`tests/blackbox/`),
end-to-end benchmarks (`scripts/bench_gateway.py`, `scripts/soak_1h.py`, `scripts/test_cross_session_memory.py`),
voice authoring (`scripts/design_voice.py`, `scripts/build_voice_registry.py`),
and GGUF conversion utilities.

## Performance Snapshot (RTX 3070 8 GiB, Native Windows)

| Metric | Result |
|---|---:|
| Process count | **1** (`echobridge-server.exe` + `memkernel.dll`, single `llama.cpp`) |
| Whole-card VRAM (`nvidia-smi.exe`) | **5,282–5,327 MiB** (≥ 2.6 GiB free headroom on 8 GiB GPU) |
| Startup to `/readyz` | **8.5–11.9 s** (warm) |
| ASR final → first audio p50 (with MemKernel) | **47.0 ms** (audible **93.2 ms**, `+1.3 ms` vs pre-MemKernel) |
| Voice barge-in cancel latency p50 | **0.4 ms** (max 0.7 ms, 0 stale frames) |
| MemKernel recall cache hit / p50 (30-turn E2E) | **100.0% (35/35)** / **0.07 ms** |
| Cross-session voice memory accuracy (across restart) | **8/8 (100.0%)** (`mk_store_verify_invariants` PASS) |
| TTS first chunk / RTF p50 | **73.2–77.5 ms / 0.172–0.185** |
| FLEURS-100 Mandarin CER | **2.11%** (Q8_0+Q8_0) |
| 2-hour continuous soak (815 turns, 40 reconnects) | **0 errors, +27 MiB VRAM / +32.6 MB RSS drift, invariants PASS** |

## Quick Start

### Option A: Native Windows (Recommended, No WSL)

```powershell
# 1. Build llama.cpp CUDA fork + MemKernel + EchoBridge engine + stage runtime DLLs
#    -OpenSslRoot is the OpenSSL 3 folder that holds include\, lib\ and bin\
powershell -ExecutionPolicy Bypass -File scripts\build_windows.ps1 -Jobs 8 -OpenSslRoot C:\path\to\openssl

# 2. Copy config\echobridge.example.env, fill it in, then run interactively with it
build\win\echobridge-server.exe --env-file C:\path\to\echobridge.env

# 3. Install logon auto-start task & check status
powershell -ExecutionPolicy Bypass -File deploy\windows\install-startup-task.ps1 `
  -EnvFile C:\path\to\echobridge.env -LogFile C:\path\to\server.log -StartNow
powershell -ExecutionPolicy Bypass -File deploy\windows\status.ps1
```

See [`deploy/windows/README.md`](deploy/windows/README.md) and [`docs/DEPLOY.md`](docs/DEPLOY.md).

### Option B: Linux / WSL2 (Single-Process systemd)

```bash
# 1. Build llama.cpp fork + MemKernel + C++ engine on native Linux filesystem
cmake -S ~/src/MemKernel/cpp -B ~/build/memkernel -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DLLAMA_CPP_DIR=~/src/llama.cpp -DLLAMA_CPP_BUILD_DIR=~/src/llama.cpp/build
cmake --build ~/build/memkernel --target memkernel test_capi -j$(nproc)

cmake -S engine -B ~/build/echobridge -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DLLAMA_CPP_DIR=~/src/llama.cpp -DLLAMA_CPP_BUILD_DIR=~/src/llama.cpp/build \
  -DMEMKERNEL_DIR=~/src/MemKernel -DMEMKERNEL_BUILD_DIR=~/build/memkernel
cmake --build ~/build/echobridge -j$(nproc)

# 2. Install single-process systemd service + watchdog
bash deploy/install.sh --user --bin ~/build/echobridge/echobridge-server
bash deploy/status.sh --user
```

## Health & Endpoints

```bash
curl http://127.0.0.1:18787/healthz
curl http://127.0.0.1:18787/readyz
curl http://127.0.0.1:18787/metrics
curl -H "Authorization: Bearer $ECHOBRIDGE_TOKEN" http://127.0.0.1:18787/voices
```

## Verification & Benchmarks

All verification scripts process PCM bytes and timings only (zero audio playback):

```bash
# Protocol black-box suite (263 tests, about 10 min with two workers); --quick runs 186 of them, without the long ones.
# It needs the GPU to itself, so stop the service first.  Memory is empty and unsaved in the tests.
# On Windows run it in Git Bash; the defaults there are build\win and E:\EchoBridge\config\echobridge.env.
ECHOBRIDGE_BB_CMD=~/build/echobridge/echobridge-server bash scripts/test_blackbox.sh [--quick]

# 30-turn live LLM benchmark + 5 voice cancels
python scripts/bench_gateway.py --turns 30 --voice-cancels 5 --out var/bench/e2e_30.json

# Cross-session long-term voice memory test (tell facts -> restart -> recall)
python scripts/test_cross_session_memory.py

# Continuous FakeLLM soak (VRAM + RSS + latency drift + MemKernel invariants)
python scripts/soak_1h.py --cmd '.\build\win\echobridge-server.exe' \
  --env-file /path/to/echobridge.env --duration-s 7200
```

## Documentation

- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) — Engine architecture, module map, VRAM budget, CUDA stream priorities, `llama.cpp` fork, and build guide.
- [`docs/MEMKERNEL.md`](docs/MEMKERNEL.md) — [MemKernel](https://github.com/flufy3d/MemKernel) long-term memory integration design, Phase 0–3 benchmarks, and findings.
- [`docs/PROTOCOL.md`](docs/PROTOCOL.md) — Realtime WebSocket & HTTP API contract, turn lifecycle, and protocol invariants.
- [`docs/DEPLOY.md`](docs/DEPLOY.md) — Native Windows and Linux deployment, Tailscale Serve, and troubleshooting.
- [`docs/VOICES.md`](docs/VOICES.md) — Multi-voice registry, `.voice.json` code cache, and adding new voices.
- [`deploy/windows/README.md`](deploy/windows/README.md) — Windows build, logon task, and status commands.

## 中文简介

EchoBridge 是开源、自托管的单进程 C++/CUDA 实时语音 AI 引擎，兼容豆包 Realtime WebSocket 协议，原生支持 **Windows** 与 **Linux**。单张 8 GB 消费级显卡（RTX 3070）下同进程常驻 Silero VAD、Qwen3-ASR-0.6B、Qwen3-TTS-0.6B、本地抢跑模型 Qwen3-0.6B 以及 [**MemKernel**](https://github.com/flufy3d/MemKernel) **长期记忆**（Qwen3-Embedding + Qwen3-Reranker Q8_0，全进程共享单份 `llama.cpp`），整卡显存约 **5.30 GB**（余量 ≥ 2.6 GiB），ASR 结束到首音 **p50 47.0 ms**，打断延迟 **0.4 ms**，跨会话记忆实测 **8/8（100%）**，通过 2 小时 815 轮连续零故障压测，并附 263 项协议黑盒测试。详见 [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) 与 [`docs/MEMKERNEL.md`](docs/MEMKERNEL.md)。

## License

[MIT](LICENSE)

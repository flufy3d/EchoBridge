# EchoBridge

**An open-source, self-hosted, single-process C++/CUDA realtime voice AI engine.**

EchoBridge runs streaming VAD, ASR, local pre-emptive reply, cloud LLM streaming,
and streaming cloned-voice TTS inside **one native C++ process** (`echobridge-server`),
exposing a Doubao-compatible Realtime WebSocket API on both **native Windows** and **Linux**.

> ✅ **Status: Phase 9 Complete (Single-Process C++/CUDA Engine).**
> All four local models (Silero VAD + Qwen3-ASR-0.6B Q8_0 + Qwen3-TTS-0.6B Q8_0 +
> Qwen3-0.6B Preempt Q4_K_M) run in-process on `llama.cpp` + custom CUDA kernels with
> **5-tier hardware CUDA stream priorities** (`asr_final > preempt > tts_first > tts_continue > asr_spec`).
> On an RTX 3070 8 GiB (native Windows 10 Pro, zero WSL overhead):
> - Whole-card VRAM: **3.47 GB (`3,550–3,567 MiB`)** (down from 6.52 GB vLLM baseline, **529 MiB under 4 GB**)
> - Startup to `/readyz`: **6.8 s** (warm) / **~25 s** cold vs 328.6 s vLLM baseline
> - ASR final → first audio: **45.7 ms p50** (audible **93.4 ms p50**, vs 768–1185 ms baseline)
> - Voice barge-in cancel: **0.7 ms p50** (max 1.0 ms, 0 stale frames, vs 126 ms baseline)
> - 1-hour continuous stress test: **402 turns / 20 reconnects / 0 errors / −8 MiB VRAM drift / +9.5 MB RSS drift**
>
> Full engineering record and acceptance gates: [`docs/PHASE9.md`](docs/PHASE9.md).

---

## Architecture

```text
Client ── WSS ──▶ Tailscale Serve (optional, tailnet-only HTTPS/WSS)
                     │ http://127.0.0.1:18787
                     ▼
        echobridge-server(.exe)   [single C++/CUDA process, ~3.55 GB total GPU]
          ├── Silero VAD v6.2.3   (CPU float64, 0 MiB VRAM)
          ├── Qwen3-ASR-0.6B      (Q8_0+Q8_0, stream prio -5 final / 0 spec, 1,210 MiB)
          ├── Qwen3-0.6B Preempt  (Q4_K_M, stream prio -4, 470 MiB)
          ├── Qwen3-TTS-0.6B      (Q8_0+Q8_0, fused frame kernel + 12-frame Code2Wav,
          │                        stream prio -3 first / -2 continue, 1,252 MiB)
          └── Cloud LLM Client    (OpenCode Go / DeepSeek / OpenAI-compatible SSE + tools)
```

Legacy Python gateway, vLLM-Omni TTS worker, and vLLM/HF ASR workers have been removed.
Python is now used only for the protocol black-box test suite (`tests/blackbox/`),
end-to-end benchmarks (`scripts/bench_gateway.py`, `scripts/soak_1h.py`), and GGUF conversion tools.

## Performance Snapshot (RTX 3070 8 GiB)

| Metric | Phase 0 (Python + vLLM) | Phase 9 Final (C++ Native Win) |
|---|---:|---:|
| Processes | 3 (gateway + vLLM TTS + vLLM ASR) | **1** (`echobridge-server.exe`) |
| Whole-card VRAM (`nvidia-smi.exe`) | 6,681 MiB | **3,550–3,567 MiB** (≤ 4,096 MiB) |
| Startup to `/readyz` | 328.6 s (cold) | **6.8 s** (warm) / **~25 s** (cold) |
| ASR final → first audio p50 | 1,185 ms | **45.7 ms** (audible **93.4 ms**) |
| Voice cancel latency p50 | 126 ms | **0.7 ms** (max 1.0 ms, 0 stale) |
| TTS first chunk / RTF p50 | 300 ms / 0.35 | **73.2–77.5 ms / 0.172–0.185** |
| FLEURS-100 Mandarin CER | 2.08% | **2.11%** (Q8_0+Q8_0) |
| 1-hour soak (402 turns, 20 reconnects) | — | **0 errors, −8 MiB VRAM / +9.5 MB RSS** |

## Quick Start

### Option A: Native Windows (Recommended, No WSL)

```powershell
# 1. Build llama.cpp CUDA fork + EchoBridge engine + stage DLLs
powershell -ExecutionPolicy Bypass -File scripts\build_windows.ps1 -Jobs 8

# 2. Run interactively with your env file
E:\build\echobridge-win\echobridge-server.exe --env-file E:\EchoBridge\config\echobridge.env

# 3. Install logon auto-start task & check status
powershell -ExecutionPolicy Bypass -File deploy\windows\install-startup-task.ps1 -StartNow
powershell -ExecutionPolicy Bypass -File deploy\windows\status.ps1
```

See [`deploy/windows/README.md`](deploy/windows/README.md) and [`docs/DEPLOY.md`](docs/DEPLOY.md).

### Option B: Linux / WSL2 (Single-Process systemd)

```bash
# 1. Build llama.cpp fork + C++ engine on native Linux filesystem
cmake -S engine -B ~/build/echobridge -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DLLAMA_CPP_DIR=~/src/llama.cpp -DLLAMA_CPP_BUILD_DIR=~/src/llama.cpp/build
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
# Protocol black-box suite (241 frozen + 21 preempt = 262 tests)
ECHOBRIDGE_BB_CMD=~/build/echobridge/echobridge-server bash scripts/test_blackbox.sh

# 30-turn live OpenCode Go / DeepSeek benchmark + 5 voice cancels
python scripts/bench_gateway.py --turns 30 --voice-cancels 5 --out var/bench/e2e_30.json

# 1-hour continuous FakeLLM soak (VRAM + RSS + latency drift)
python scripts/soak_1h.py --cmd E:\build\echobridge-win\echobridge-server.exe \
  --env-file E:\EchoBridge\config\echobridge.env --duration-s 3600
```

## Documentation

- [`docs/PHASE9.md`](docs/PHASE9.md) — Complete Phase 9 C++ engine design, CUDA kernels, benchmarks, and Stage 0–5 acceptance record.
- [`docs/DEPLOY.md`](docs/DEPLOY.md) — Native Windows and Linux single-process deployment, Tailscale Serve, and troubleshooting.
- [`deploy/windows/README.md`](deploy/windows/README.md) — Windows build, logon task, and status commands.
- [`docs/VOICES.md`](docs/VOICES.md) — Multi-voice registry and reference audio/code cache workflow.
- [`docs/CONTEXT.md`](docs/CONTEXT.md) & [`docs/ACCEPTANCE.md`](docs/ACCEPTANCE.md) — WebSocket protocol contract.

## 中文简介

EchoBridge 是开源、自托管的单进程 C++/CUDA 实时语音 AI 引擎，兼容豆包 Realtime WebSocket 协议，原生支持 **Windows** 与 **Linux**。单张 8 GB 消费级显卡（RTX 3070）下同进程常驻 Silero VAD、Qwen3-ASR-0.6B、Qwen3-TTS-0.6B 与本地抢跑模型 Qwen3-0.6B，整卡显存仅 **~3.55 GB**，ASR 结束到首音 **p50 45.7 ms**，打断延迟 **0.7 ms**，已通过 1 小时 402 轮连续零故障压测。详见 [`docs/PHASE9.md`](docs/PHASE9.md)。

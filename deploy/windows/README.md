# Windows Native Deployment (No WSL)

EchoBridge runs natively on Windows as a single C++/CUDA process
(`echobridge-server.exe` + `memkernel.dll`) with Silero VAD, Qwen3-ASR Q8_0,
Qwen3-TTS Q8_0, Qwen3-0.6B Preempt Q4_K_M, and MemKernel v1.0.0 (Qwen3-Embedding
+ Qwen3-Reranker Q8_0) resident in **~5.30 GB** whole-card VRAM on an RTX 3070
8 GB (≥ 2.6 GiB free headroom), starting in **~9–12 s** with zero WSL overhead.

## 1. Build

```powershell
powershell -ExecutionPolicy Bypass -File scripts\build_windows.ps1 -Jobs 8
```

Produces `E:\Projects\EchoBridge\build\win\echobridge-server.exe` (under the
gitignored `build/` directory) and stages all required `llama.cpp` / `memkernel.dll`
/ CUDA / OpenSSL 3 DLLs alongside it. Local build toolchains live under
`build/tools/`.

## 2. Stage models, voices, and config

- Models (`E:\EchoBridge\models\`):
  - `qwen3tts-0.6b-talker-q8_0.gguf`
  - `qwen3tts-0.6b-mmproj-q8_0.gguf`
  - `qwen3asr-0.6b-text-q8_0.gguf`
  - `qwen3asr-0.6b-mmproj-q8_0.gguf`
  - `qwen3-0.6b-q4_k_m.gguf`
  - `qwen3-embedding-0.6b-q8_0.gguf`
  - `qwen3-reranker-0.6b-q8_0.gguf`
  - `silero-vad-6.2.3-f32.gguf`
- Voices (`E:\EchoBridge\voices\mingyue\`): `voices.json`, `mingyue_v1.voice.json`,
  `reference.wav`, `reference.txt`, `candidate_*.wav`.
- Config (`E:\EchoBridge\config\echobridge.env`): copied from
  `config/echobridge.example.env` with Windows paths (including
  `ECHOBRIDGE_MEMKERNEL_*` model and `E:\EchoBridge\data\memory.npz` store paths)
  and your secrets (never commit).

## 3. Run / Install logon task (no admin required)

```powershell
# Interactive test run:
E:\Projects\EchoBridge\build\win\echobridge-server.exe --env-file E:\EchoBridge\config\echobridge.env

# Install logon auto-start task (replaces legacy WSL tasks):
powershell -ExecutionPolicy Bypass -File deploy\windows\install-startup-task.ps1 -StartNow

# Check one-screen status (/healthz, /readyz, VRAM, Tailscale):
powershell -ExecutionPolicy Bypass -File deploy\windows\status.ps1

# Uninstall:
powershell -ExecutionPolicy Bypass -File deploy\windows\uninstall-startup-task.ps1
```

## 4. Tailscale Serve (tailnet-only HTTPS/WSS)

```powershell
tailscale serve --bg --https=8443 http://127.0.0.1:18787
tailscale serve status
```

Never bind `0.0.0.0` or enable Tailscale Funnel.

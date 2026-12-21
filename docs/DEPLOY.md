# EchoBridge 部署运维（单进程 C++/CUDA 引擎）

> 适用：**原生 Windows 10/11（推荐，无需 WSL）** 或 **原生 Linux / WSL2 Ubuntu（systemd）**。
> 安全原则：服务默认仅监听 `127.0.0.1:18787`；对外仅通过 Tailscale Serve（tailnet-only HTTPS/WSS）暴露；禁止 `0.0.0.0` 暴露与 Tailscale Funnel。

## 1. 进程拓扑

EchoBridge 为**单进程 C++/CUDA 引擎**，本地语音模型、MemKernel 长期记忆模型与云端 LLM 客户端运行在同一进程内（全进程仅加载一份 `llama.cpp`）：

```text
客户端 ── wss://<host>.<tailnet>.ts.net:8443 ── Tailscale Serve（仅 tailnet）
                                                    │ http://127.0.0.1:18787
                                                    ▼
                                        echobridge-server(.exe)
                                          ├── Silero VAD (CPU float64, 0 MiB)
                                          ├── Qwen3-ASR-0.6B Q8_0 (CUDA prio -5 / 0, 1202 MiB)
                                          ├── Qwen3-0.6B Preempt Q4_K_M (CUDA prio -4, 468 MiB)
                                          ├── Qwen3-TTS-0.6B Q8_0 (CUDA prio -3 / -2, 1252 MiB)
                                          ├── MemKernel v1.0.0 Q8_0 (CUDA prio LOW + pause/resume, 1702 MiB)
                                          └── Cloud LLM Client (OpenSSL 3 / HTTPS SSE)
```

- RTX 3070 8 GB 上全量常驻整卡显存约 **5.30 GB（5,282–5,327 MiB）**，留有 **≥ 2.6 GiB** 余量。
- 模型、音色、持久化记忆库（`.npz`）、审计日志、配置（含 token 与 LLM API key）与日志均位于仓库外，不入库。

## 2. 所需模型与音色文件（总计约 3.86 GB）

| 文件 | 大小 | 用途 |
|---|---:|---|
| `qwen3tts-0.6b-talker-q8_0.gguf` | 617 MB | Qwen3-TTS talker |
| `qwen3tts-0.6b-mmproj-q8_0.gguf` | 560 MB | Qwen3-TTS code predictor + Code2Wav + 声纹编码器 |
| `qwen3asr-0.6b-text-q8_0.gguf` | 768 MB | Qwen3-ASR 文本解码器 |
| `qwen3asr-0.6b-mmproj-q8_0.gguf` | 205 MB | Qwen3-ASR 音频编码器 |
| `qwen3-0.6b-q4_k_m.gguf` | 462 MB | 本地抢跑短语模型（`ECHOBRIDGE_PREEMPT=1`） |
| `qwen3-embedding-0.6b-q8_0.gguf` | 639 MB | MemKernel 向量召回模型（Option C） |
| `qwen3-reranker-0.6b-q8_0.gguf` | 639 MB | MemKernel 重排模型（含 2-row `[yes, no]` `cls.output.weight`） |
| `silero-vad-6.2.3-f32.gguf` | 1.2 MB | Silero VAD（CPU float64） |

音色目录（例如 `E:\EchoBridge\voices\mingyue\` 或 `~/.cache/echobridge/voices/mingyue/`）：
包含 `voices.json`、`mingyue_v1.voice.json`、`reference.wav`、`reference.txt` 及 `candidate_*.wav`。

## 3. 原生 Windows 部署（推荐，零 WSL 开销）

### 3.1 编译打包

```powershell
# 依赖：VS 2022 MSVC + CMake/Ninja + CUDA 12.x SDK + OpenSSL 3
powershell -ExecutionPolicy Bypass -File scripts\build_windows.ps1 -Jobs 8
```

产物位于 `E:\Projects\EchoBridge\build\win\echobridge-server.exe`（`build/` 已在 `.gitignore` 中忽略），同目录已自动拷贝全部运行时 DLL（`llama.dll`、`mtmd.dll`、`ggml*.dll`、`memkernel.dll`、`cudart64_*.dll`、`cublas*.dll`、`libssl-3-x64.dll`、`libcrypto-3-x64.dll`）。

### 3.2 配置文件

复制 `config/echobridge.example.env` 到 `E:\EchoBridge\config\echobridge.env`，填入真实 `ECHOBRIDGE_TOKEN`、`ECHOBRIDGE_LLM_API_KEY` 以及 Windows 模型/音色/MemKernel 持久化路径（如 `E:\EchoBridge\models\...`、`E:\EchoBridge\voices\mingyue`、`E:\EchoBridge\data\memory.npz`）。

### 3.3 启动、自启与状态检查

```powershell
# 前台测试运行（Ctrl+C 优雅退出）
E:\Projects\EchoBridge\build\win\echobridge-server.exe --env-file E:\EchoBridge\config\echobridge.env

# 注册登录自动启动任务（无需管理员权限，自动清理旧 WSL 任务）
powershell -ExecutionPolicy Bypass -File deploy\windows\install-startup-task.ps1 -StartNow

# 一屏查看进程、/healthz、/readyz、全卡显存与 Tailscale Serve 状态
powershell -ExecutionPolicy Bypass -File deploy\windows\status.ps1

# 卸载自启任务
powershell -ExecutionPolicy Bypass -File deploy\windows\uninstall-startup-task.ps1
```

日志路径默认在 `E:\EchoBridge\logs\server.log`（超过 32 MB 自动轮转）。需要额外健康探针拉起时，可运行 `deploy\windows\watchdog.ps1`。

## 4. Linux / WSL2 部署（单进程 systemd）

### 4.1 编译（务必在 Linux 原生 ext4 文件系统编译，勿在 `/mnt/` 下编译）

```bash
# 1. 编译 llama.cpp fork（支持 5 级 CUDA 流优先级与 Qwen3-TTS/ASR 算子）
cmake -S ~/src/llama.cpp -B ~/src/llama.cpp/build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86 \
  -DBUILD_SHARED_LIBS=ON -DLLAMA_BUILD_TOOLS=ON
cmake --build ~/src/llama.cpp/build --target llama mtmd ggml ggml-cuda ggml-cpu ggml-base -j$(nproc)

# 2. 编译 MemKernel v1.0.0（必须指向同一份 llama.cpp）
cmake -S ~/src/MemKernel/cpp -B ~/build/memkernel -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DLLAMA_CPP_DIR=~/src/llama.cpp -DLLAMA_CPP_BUILD_DIR=~/src/llama.cpp/build
cmake --build ~/build/memkernel --target memkernel test_capi -j$(nproc)

# 3. 编译 EchoBridge C++ 引擎
cmake -S /mnt/e/Projects/EchoBridge/engine -B ~/build/echobridge -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DLLAMA_CPP_DIR=~/src/llama.cpp -DLLAMA_CPP_BUILD_DIR=~/src/llama.cpp/build \
  -DMEMKERNEL_DIR=~/src/MemKernel -DMEMKERNEL_BUILD_DIR=~/build/memkernel
cmake --build ~/build/echobridge -j$(nproc)
```

### 4.2 安装与管理 systemd 单元

```bash
# WSL2 或用户级安装（无 sudo）
bash deploy/install.sh --user --bin ~/build/echobridge/echobridge-server

# 原生 Ubuntu 系统级安装
sudo bash deploy/install.sh --system --bin /usr/local/bin/echobridge-server

# 一屏状态
bash deploy/status.sh --user

# 卸载（默认保留 env 配置）
bash deploy/uninstall.sh --user
```

单元模板 `deploy/systemd/echobridge-gateway.service.in` 已配置单进程 `MemoryMax=6G`、`TimeoutStopSec=45`（预留优雅退出 `mk_session_drain` + 原子落盘时间）、`KillSignal=SIGINT`、`Restart=always`；`echobridge-watchdog.timer` 每 30 s 探测 `/healthz` 与启动宽限期后的 `/readyz`。

## 5. Tailscale Serve（tailnet-only HTTPS/WSS）

```bash
# Windows 或 Linux 均可执行
tailscale serve --bg --https=8443 http://127.0.0.1:18787
tailscale serve status
```

## 6. 故障排查

- **查看 `/readyz`**：确认 `asr`、`tts`、`vad`、`preempt`、`memkernel` 均为 `"ok": true, "state": "loaded"`，以及 `memkernel.store_state`（`loaded`/`created`/`recovered`）、`pressure`、`pending_queue` 与整卡显存（`gpu.used_mb` / `gpu.free_mb`）。若持久化 `.npz` 损坏，引擎会自动备份为 `<store>.corrupt.<ts>` 并新建空库（`store_state="recovered"`），不中断对话。
- **查看 5 级 CUDA 流优先级**：启动日志应含 `cuda stream priorities range=[-5..0] asr_final=-5 preempt=-4 tts_first=-3 tts_continue=-2 asr_spec=0`。
- **显存监控**：在 WSL2 内严禁运行 Linux `nvidia-smi`（会泄漏宿主机 NVRM 池），一律使用 `/mnt/c/Windows/System32/nvidia-smi.exe`（Windows 下直接用 `nvidia-smi.exe`）。
- **关闭抢跑模型**：若只需三模型，在 env 中设置 `ECHOBRIDGE_PREEMPT=0` 即可省去 470 MiB 显存。

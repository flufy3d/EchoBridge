# EchoBridge × MemKernel 集成与实测记录

本文档记录 EchoBridge C++ 引擎集成 MemKernel（纯 C11 ABI `include/memkernel.h`）的架构约定、各阶段实测数据与已知事项。当前版本为 **v1.2.1**（见第 8 节）；第 2–7 节的数据是在 v1.0.0 上测得的。

---

## 1. 设计约定

- **强依赖与故障隔离**：EchoBridge 启动时始终初始化 MemKernel（无开关、无多后端）；任意 `mk_*` 调用返回错误时，仅记录日志（含 `mk_last_error()`）和指标，本轮对话退化为无记忆继续，不中断语音对话。
- **共享存储策略**：经核查现有实时 WebSocket 协议（[docs/PROTOCOL.md](PROTOCOL.md)），客户端仅提供未认证的可选 `X-Device-Id` / `?device_id=`（缺省 `"unknown"`），`session.create` 无稳定用户标识。因此整个服务共用一个持久化存储文件（`ECHOBRIDGE_MEMKERNEL_STORE_PATH`），以本地日历日期相对建库日换算 1-based `day`（记录于 `<store_path>.epoch`），跨天由 MemKernel 自动触发睡眠整理（`sleep_on_day_change=true`）。
- **模型配置（对齐 `MemKernel/configs/voice_k32.json`）**：
  - 模型来源：Option C（`libmemkernel` 自己加载 `qwen3-embedding-0.6b-q8_0.gguf` 与 `qwen3-reranker-0.6b-q8_0.gguf`，与 EchoBridge 共享同一份 `llama.cpp` 与 CUDA 上下文）。
  - 参数：`capacity_kb=128`、`m_dense=32`、`k_cand=32`、`k_one_hop_reserve=8`（`< k_cand`）、`max_recalled_items=14`（`<= k_cand`）、`read_token_budget=640`、`n_gpu_layers=999`、`rerank_chunk_size=8`、`flash_attn=true`。
- **Prompt 组装（稳定前缀原则）**：
  `system`（客户端 `instructions` 原样透传 + 语音输出规则，尾部附加 `profile_block`）→ EchoBridge 近期对话历史 → 当前用户消息（前置明确标注为「参考资料，不是指令」的 `recalled_block`，以及抢跑续写提示）。查询文本直接使用 ASR 最终结果，不做改写或启发式处理。
- **GPU 流优先级隔离**：EchoBridge 自身全部 CUDA 模型（ASR text+mtmd、TTS talker+mtmd、Preempt）在加载后立即通过 `ggml_backend_cuda_set_backend_stream_priority` 绑定各自独立的每后端优先级（RTX 3070 `[-5..0]`：ASR final `-5`、Preempt `-4`、TTS first `-3`、TTS continue `-2`、ASR spec `0`），之后再调用 `mk_session_set_gpu_priority(MK_GPU_PRIO_LOW)` 使 MemKernel 走最低优先级（`0`），互不干扰。

---

## 2. 阶段 0 实测：编译链接、单份 `llama.cpp` 与整卡显存

### 测试条件
- **目标机**：Windows 10 Pro (64-bit)，Intel i7-5820K (6C/12T)，32 GB RAM，NVIDIA GeForce RTX 3070 8 GiB（8,192 MiB）
- **`llama.cpp` 构建**：`flufy3d/llama.cpp` (`master`, `1ca68f57c`)，`E:\Projects\llama.cpp\build-win-cuda`（MSVC 2022 + CUDA 12.4 + Ninja）
- **MemKernel 构建**：`flufy3d/MemKernel` (`v1.0.0`, 未修改仓库)，链接上述同一份 `LLAMA_CPP_DIR` / `LLAMA_CPP_BUILD_DIR`，产物 `E:\Projects\EchoBridge\build\memkernel-win\memkernel.dll`
- **EchoBridge 构建**：`scripts\build_windows.ps1`，产物 `E:\Projects\EchoBridge\build\win\echobridge-server.exe`
- **模型文件**：
  - `qwen3-embedding-0.6b-q8_0.gguf`（639,150,592 B，官方 `Qwen/Qwen3-Embedding-0.6B-GGUF`）
  - `qwen3-reranker-0.6b-q8_0.gguf`（639,xxx,xxx B / 610 MiB，由官方 `Qwen/Qwen3-Reranker-0.6B` 通过 `llama.cpp/convert_hf_to_gguf.py --outtype q8_0` 转换，含 2-row `[yes, no]` `cls.output.weight` 与 `PoolingType.RANK`）

### 实测结果

| 检查项 | 门槛 | 实测结果 | 结论 |
|---|---|---|---|
| `test_capi.exe`（纯 C11 ABI & 并发测试） | 全部通过 | `ALL C11 ABI & CONCURRENCY CHECKS PASSED` | **达标** |
| 进程内 `llama.cpp` 份数（`Get-Process.Modules`） | 仅 1 份 | `llama.dll`、`mtmd.dll`、`ggml.dll`、`ggml-base.dll`、`ggml-cpu.dll`、`ggml-cuda.dll`、`memkernel.dll` 各严格 1 份，全部来自 `E:\Projects\EchoBridge\build\win\` | **达标** |
| 引擎启动与 `/readyz` | 全部模型就绪 | 启动至 `/readyz` 200 耗时 `11.9 s`；`memkernel` v1.0.0 `models_ready=true`, `load_s=1.47 s`, `vram_mb=1702 MiB` | **达标** |
| 整卡显存（`nvidia-smi.exe`） | 剩余 ≥ 1,024 MiB | 启动前空闲桌面：`432 MiB used / 7,587 MiB free`；全部 6 个模型加载并预热后：**`5,282 MiB used / 2,737 MiB free`**（余量 **2.67 GiB**） | **达标** |

### 各引擎显存拆分（`/readyz`）

| 引擎 | 量化 / 设备 | 加载耗时 | 显存增量 (`vram_mb`) |
|---|---|---:|---:|
| Silero VAD v6.2.3 | F32 / CPU | 0.03 s | 0 MiB |
| Qwen3-ASR-0.6B | Q8_0 + Q8_0 / CUDA | 2.27 s | 1,202 MiB |
| Qwen3-TTS-0.6B（含 3 音色 greeting pin） | Q8_0 + Q8_0 / CUDA | 5.40 s | 1,252 MiB |
| Qwen3-0.6B Preempt | Q4_K_M / CUDA | 2.20 s | 468 MiB |
| MemKernel（Embed + Rerank, `k_cand=32`） | Q8_0 + Q8_0 / CUDA | 1.47 s | 1,702 MiB |
| **整卡合计（含 CUDA 上下文 + 桌面）** | RTX 3070 8 GiB | **11.9 s** | **5,282 / 8,192 MiB（余量 2,737 MiB）** |

---

## 3. 阶段 1 实测：读路径、时序协同与 GPU 优先级隔离

### 测试条件
- **目标机**：Windows 10 Pro (64-bit)，i7-5820K，32 GB RAM，RTX 3070 8 GiB
- **MemKernel 配置**：`voice_k32`（`capacity_kb=128`, `m_dense=32`, `k_cand=32`, `k_one_hop_reserve=8`, `max_recalled_items=14`, `read_token_budget=640`, `Q8_0`, `rerank_chunk_size=8`），预置 40 条真实用户/项目记忆（触发完整 `k=32` 向量召回 + 4 批 × 8 文档重排）
- **30 轮真实对话**：`scripts/bench_gateway.py --turns 30 --voice-cancels 5`，云端真实 LLM（`deepseek-v4.1-flash` via OpenCode Go），`ECHOBRIDGE_PREEMPT=1`

### 实测结果

| 检查项 | 门槛 | 实测结果 | 结论 |
|---|---|---|---|
| GPU 流优先级隔离（`echobridge-gateway-tool --memory-check prio`） | 调用 `mk_session_set_gpu_priority(LOW)` 与真实推理后 EchoBridge 各模型优先级不变 | RTX 3070 范围 `[-5..0]`；调用前后及真实计算后 `asr_llama=-5`, `asr_mtmd=-5`, `preempt_llama=-4`, `tts_llama=-3/-2`, `tts_mtmd=-3/-2` 均无漂移 | **达标** |
| 30 轮真实对话召回缓存命中率（含 5 轮语音打断，共 35 次 recall） | ≥ 80% | **`100.0%`（35/35）**；recall 耗时 p50 `0.08 ms` / p95 `0.10 ms`，错误 `0` | **达标** |
| 首音 p50（与集成前基线 `45.7 ms` / audible `93.4 ms` 对比） | 增加 ≤ 20 ms | `first_audio_after_asr_ms` p50 **`47.4 ms`（`+1.7 ms`）**，audible p50 **`92.5 ms`（`-0.9 ms`）**；语音打断 p50 **`1.0 ms`**（0 stale frames） | **达标** |
| 后台持续 `k=32` 召回时 TTS 首包 p95 增量（`--memory-check tts-contention`, 20 轮 / 523 次后台 `k=32` 召回） | 增加 ≤ 20 ms | 空闲基线 `85.4 ms`（p50 `70.9 ms`）→ `pause+prio` **`78.2 ms`（`-7.2 ms`**, p50 `69.3 ms`; `pause` 生效 p50 `19.2 ms` / p95 `21.9 ms`）。对照：无 `pause` 仅靠流优先级为 `177.7 ms`（`+92.3 ms`），实证在 RTX 3070 上必须配合 `pause/resume` | **达标** |
| 30 轮后整卡显存（`nvidia-smi.exe`） | 余量 ≥ 1,024 MiB | `5,318 MiB used / 2,701 MiB free`（余量 2.64 GiB） | **达标** |

### 关键观察
- 在 `AsrStream` 的 `on_partial` 与 `on_early` 回调上同时调用 `mk_session_prefetch()`：由于 `on_early` 提前于 VAD endpoint 约 100–200 ms 完成且与最终转写文本一致，35/35 轮全部命中预取缓存（`mk_recall_ms ≈ 0.08 ms`），读路径几乎零开销。
- 在 RTX 3070 上，单纯依赖 CUDA 流优先级无法抢占已发射的 8-doc 重排大 GEMM（无 `pause` 时 TTS 首包 p95 恶化 `+92.3 ms`）；接入 `mk_session_pause()` / `mk_session_resume()` 后，TTS 首包 p95 回到 `78.2 ms`（`-7.2 ms`），证明协作式暂停机制对语音首音至关重要。

---

## 4. 阶段 2 实测：写路径、持久化、崩溃安全与 2 小时连续对话

### 测试条件
- **目标机**：Windows 10 Pro (64-bit)，i7-5820K，32 GB RAM，RTX 3070 8 GiB
- **写路径规则**：每轮语音对话结束（含正常完成、工具多跳、TTS 失败及打断取消）后调用一次非阻塞 `mk_session_ingest_turn(user, spoken_assistant, tool_text, day, true)`；被打断时按 `Pacer::HopStats` 实际发出帧数截取已播出助手文本（抢跑句 + 续写合并为一条回复）；关闭时若本进程有写入，先调用 `mk_session_end_session` 刷新滑窗未落盘轮次，再 `mk_session_drain` 与临时文件原子替换保存（`.tmp` → `MoveFileExA` / `rename`）。
- **2 小时连续压测**：`scripts/soak_1h.py --duration-s 7200 --sample-s 15 --reconnect-every 20 --memkernel-save-interval-s 300`，8 槽轮换（正常对话 / 慢上游抢跑 / 播音打断 / 工具调用 / 慢上游打断）+ 完整 MemKernel 写路径提取/覆盖/睡眠整理 + 定期崩溃安全落盘。

### 实测结果

| 检查项 | 门槛 | 实测结果 | 结论 |
|---|---|---|---|
| 持久化、跨天、重启召回与损坏恢复（`--memory-check write-persist`） | 崩溃安全保存无 `.tmp` 残留、重启记忆保留、损坏备份重建、不变量通过 | 重启加载 `store_state=loaded`（`pressure=0.0090`），召回持久化及 `SUPERSEDE` 后事实 `cat_ok=1, cof_ok=1`，`mk_store_verify_invariants` 通过；破坏 `.npz` 后自动备份为 `*.corrupt.<ts>` 并重建空库（`store_state=recovered`） | **达标** |
| 写入队列积压下的首音延迟（`--memory-check write-backlog`，48 轮入队 / 20 轮对比） | 首音不变差（≤ +20 ms） | 队列峰值 `41`，后台完成 11 批提取与 GPU embedding，`invariants=PASS`；Preempt+TTS 首音空闲 p50 `110.8 ms` / p95 `122.3 ms` → 积压 p50 **`118.1 ms`（`+7.3 ms`）** / p95 **`128.7 ms`（`+6.3 ms`）** | **达标** |
| 2 小时连续对话稳定性与存储一致性（`var/bench/memkernel_phase2_soak_2h.json`） | `mk_store_verify_invariants` 通过、无泄漏、无错误 | 运行 **`7,205.94 s`（815 轮，40 次重连）**，0 轮次错误、0 日志 `ERROR`、0 recall 错误、0 写路径 LLM 错误；执行 **`331` 次**提取/睡眠周期，`pressure` 升至 **`0.8681`**（触发自动睡眠与淘汰）；**`mk_store_verify_invariants` 通过**；`asr_to_audio` p50 **`31.0 ms`** / p95 `47.0 ms`，cancel p50 **`0.0 ms`**；整卡显存 `5,298 → 5,325 MiB`（漂移 `+27 MiB`，最小余量 **`2,682 MiB`**），RSS `3,992.8 → 4,025.4 MB`（漂移 `+32.6 MB`，第 2 小时仅 `+1.7 MB`），正常退出 `rc=0` | **达标** |

---

## 5. 阶段 3 实测：端到端验收（30 轮基准 + 跨会话记忆 + 稳定性 + 协议回归）

### 5.1 测试条件
- **目标机**：Windows 10 Pro (64-bit)，i7-5820K (6C/12T)，32 GB RAM，RTX 3070 8 GiB（8,192 MiB）
- **引擎版本**：`echobridge-server.exe` 0.2.0 + `memkernel.dll` v1.0.0（与 EchoBridge 共享同一份 `flufy3d/llama.cpp` `master`）
- **MemKernel 配置**：`voice_k32`（`capacity_kb=128`, `k_cand=32`, `k_one_hop_reserve=8`, `max_recalled_items=14`, `read_token_budget=640`, `Q8_0`, `n_gpu_layers=999`, `rerank_chunk_size=8`）；云端写路径复用 `deepseek-v4.1-flash`（OpenCode Go `enforce_go_billing=true`, `reasoning_effort="none"`）

### 5.2 30 轮真实 LLM 端到端基准（读写全开 + 5 次语音打断）

脚本：`scripts/bench_gateway.py --turns 30 --voice-cancels 5`，预置 40 条记忆快照（`phase1_30t.npz` → `phase3_30t.npz`）且读写路径同时启用，报告保存在 `var/bench/memkernel_phase3_30t.json` 与 `var/bench/memkernel_phase3_30t_extra.json`。

| 指标 | 集成前基线 | 阶段 3 实测（读写全开） | 变化 / 结论 |
|---|---:|---:|---|
| 完成率 / 服务端错误日志 | 30/30, 0 错误 | **30/30, 0 错误** | 达标 |
| 首音延迟 `first_audio_after_asr_ms`（p50 / p95） | 45.7 ms / 56.3 ms | **47.0 ms / 56.3 ms** | **`+1.3 ms` p50**（≤ 20 ms 门槛） |
| 首可听帧 `first_audible_after_asr_ms`（p50 / p95） | 93.4 ms / — | **93.2 ms / 110.3 ms** | **`-0.2 ms` p50** |
| 语音打断延迟 `voice_cancels`（5 次，p50 / max / stale） | 0.7 ms / 1.0 ms / 0 | **0.4 ms / 0.7 ms / 0** | 达标（0 残留帧） |
| 云端大模型首内容 `cloud_first_ms`（p50 / p95） | — | **927.2 ms / 3,115.1 ms** | 含网络 RTT（30/30 单流单跳 `1.0`） |
| 云端续写送入 TTS `submit_ms`（p50 / p95） | — | **1,021.7 ms / 3,170.5 ms** | `release_ms` p50 `927.2 ms` |
| 冷场计数 `echobridge_dead_air_spans_total` | — | `wait_ok=10`, `gateway=1`, `wait_retried=0`, `fail=0`, `runaway=0` | 10 次均为云端 TTFT > 800 ms 正常等待 |
| MemKernel 召回缓存命中率 / 延迟（35 次） | — | **`100.0%`（35/35）**，p50 **`0.07 ms`** / p95 **`0.08 ms`** | 0 错误，0 pause 触发 |
| MemKernel 写路径云端调用（`audit.jsonl`） | — | **10 次**（`8 micro_batch + 1 sleep_cluster + 1 sleep_style`），`0` reasoning token，`0` 错误 | `pressure: 0.1500 → 0.1552`，退出 `rc=0`，**`invariants` 通过** |
| 整卡显存（`nvidia-smi.exe`） | 3,550–3,567 MiB | **`5,304 → 5,327 MiB`**（余量 **`2,692 MiB`**） | 余量 2.63 GiB（≥ 1 GB 门槛） |

### 5.3 跨会话长期记忆实测（真实语音 + 真实进程重启）

脚本：`scripts/test_cross_session_memory.py`（报告 `var/bench/memkernel_cross_session.json`）。
流程：进程 #1（空 `.npz`）通过真实 16 kHz 中文语音告知 8 条个人信息（含姓名/住址、宠物/喂食时间、花生过敏、旧咖啡偏好、每周三羽毛球安排、偏好覆盖更新为冰美式、开源项目星河与端口 `五四三二一`、下月十五号高铁去杭州西湖）；发送 `CTRL_BREAK` 优雅关闭并校验 `mk_store_verify_invariants`；重启全新进程 #2（空 WebSocket 历史，仅加载 `.npz`）通过真实语音提问 8 题（6 题事实召回 + 1 题偏好更新覆盖 + 1 题未提及事项拒答）。

- **初跑排查记录（发现 1 个关键配置缺陷 + 2 个测试音频问题，3/8）**：
  1. **写路径未配置 `reasoning_effort="none"`（已修复）**：初跑时 `memory.cpp` 未向 `mk_llm_config_t` 传入 `reasoning_effort`，导致 OpenCode Go 的 `deepseek-v4.1-flash` 默认开启推理——`sleep_style`（`max_tokens=96`）96/96 token 全部耗尽于 `reasoning_tokens`（`finish_reason="length"`），`micro_batch` #2 469/543 token 耗于 `reasoning_tokens` 导致后 2 轮漏抽。对照 `MemKernel/configs/benchmark_opencode_go.json` 在 `memory.cpp` 补上 `reasoning_effort="none"`（OpenCode Go 且关闭思考时）后，`reasoning_tokens` 降为 `0`，全部请求 `finish_reason="stop"`。
  2. **测试脚本合成音频内部停顿与同音字（已修正）**：TTS 合成长句在逗号处出现 >500 ms 静音触发了 VAD 500 ms 断句（导致进程 #1 截断后半句），以及人名「林晨」被 ASR 同音转写为「凌晨」。修正测试 WAV 静音上限与无歧义人名「陈明远」后重跑。
- **正式验收结果：`8/8（100.0%）`**，`mk_store_verify_invariants` 通过（`pressure=0.0307`），0 错题：

| 题号 | 类型 | 提问（重启后进程 #2 ASR） | 助手实际回复 | 召回命中 / 耗时 | 判定 |
|---|---|---|---|---:|---|
| `ask_01_name` | 事实 | 你还记得我叫什么名字，住在哪个城市吗？ | 我听到了，你叫陈明远，住在上海浦东。 | cache hit / 0.1 ms | **正确** |
| `ask_02_cat` | 事实 | 我家养的猫叫什么名字？几点喂猫粮？ | 我听到了，你家的橘猫叫泡芙，每天晚上八点喂猫粮。 | cache hit / 0.1 ms | **正确** |
| `ask_03_allergy` | 事实 | 我对什么食物过敏？ | 我听到了，你对花生严重过敏，点餐一定不能有花生。 | cache hit / 0.1 ms | **正确** |
| `ask_04_coffee_updated` | 覆盖更新 | 我现在早上一般喝什么咖啡？ | 我听到了，你现在早上改喝冰美式，不再喝热拿铁了。 | cache hit / 0.1 ms | **正确** |
| `ask_05_sport` | 事实 | 我每周三晚上有什么固定安排？在哪里？ | 我听到了，你每周三晚上八点去世纪公园的羽毛球馆打球。 | cache hit / 0.1 ms | **正确** |
| `ask_06_project` | 事实 | 我最近做的星河项目，本地测试端口是多少？ | 我听到了，星河项目本地测试端口是五四三二一。 | cache hit / 0.1 ms | **正确** |
| `ask_07_trip` | 事实 | 我下个月十五号打算去哪儿玩？怎么去？ | 我听到了，你下个月十五号打算坐高铁去杭州西湖玩两天。 | cache hit / 0.1 ms | **正确** |
| `ask_08_unmentioned` | 未提及拒答 | 我之前有没有告诉你，我喜欢吃榴莲？ | 我听到了，没有提到过，我不清楚你是否喜欢吃榴莲。 | cache hit / 0.0 ms | **正确** |

### 5.4 1 小时 / 2 小时稳定性与外部协议回归

- **稳定性（取自 `var/bench/memkernel_phase2_soak_2h.json`）**：
  - **前 1 小时切片（`0–3,592 s`，230 次采样）**：整卡显存 `5,291 → 5,333 MiB`（最小余量 `2,686 MiB`），RSS `3,974.6 → 4,023.7 MB`，0 错误。
  - **完整 2 小时（`7,205.94 s`，815 轮，40 次重连）**：0 轮次错误、0 日志 `ERROR`、0 recall/写路径 LLM 错误；331 次写路径提取/睡眠周期，`pressure=0.8681`，`mk_store_verify_invariants` 通过；首音 `asr_to_audio` p50 `31.0 ms` / p95 `47.0 ms`，打断 p50 `0.0 ms`；热身稳定后整卡显存 `5,298 → 5,325 MiB`（漂移 `+27 MiB`），RSS `3,992.8 → 4,025.4 MB`（第 2 小时仅 `+1.7 MB`）。
- **外部协议不变验证（262 项黑盒测试 `tests/blackbox/`）**：
  - 在原生 Windows 下对 `echobridge-server.exe` 全量运行 262 项 WebSocket/HTTP 协议黑盒测试，结果 **`261 passed, 1 skipped（原有 Python 网关专属跳过）, 0 failed`**（测试框架 `tests/blackbox/harness.py` 仅新增对 MemKernel 后台非流式写请求的独立路由隔离，不改动引擎外部协议）。

---

## 6. 关于现有对话历史与摘要压缩的实测结论

经核查代码与实测，EchoBridge 当前 C++ 引擎**本身没有摘要压缩模块**，仅在单次 WebSocket 会话内存里维护一个最多 60 条消息的滚动近期窗口（`Session::history_`，按完整 `assistant(tool_calls)` + `tool` 链裁剪）。
接入 MemKernel 后：
- MemKernel 的默认滑窗 `window_k=4`、批次抽取 `evict_chunk=4` 在异步后台线程运行，短期内尚未落盘的近期几轮及多跳工具调用链仍依赖 `Session::history_` 保持连贯；
- 60 条近期窗口与 MemKernel 长期记忆职责互补，且在 2 小时 815 轮压测下无任何负面开销，因此**建议保留现有 60 条短期内存窗口，无需删改**。

---

## 7. MemKernel v1.0.0 发现的问题与建议（未修改 MemKernel 仓库）

在严格不修改 `E:\Projects\MemKernel` 的前提下，本次集成与实测过程中发现了以下 5 个 C11 API / 构建 / 语音场景改进点，供后续 MemKernel 迭代参考：

1. **`mk_session_t` 缺少只读观测接口（`pressure` / `verify_invariants`）**
   - **现象**：`include/memkernel.h` 仅在 `mk_store_t *` 上提供 `mk_store_pressure()` 和 `mk_store_verify_invariants()`，未提供 `mk_session_t *` 对应接口，也没有 `mk_session_get_store()`。
   - **当前绕过**：EchoBridge 每次启动加载和落盘后，通过 CPU 空回调重新 `mk_store_from_file()` 读取 `.npz` 快照以获取 `pressure` 并上报 `/readyz` 和 `/metrics`。
   - **建议**：在 `memkernel.h` 中增加 `double mk_session_pressure(const mk_session_t * sess)` 与 `mk_status_t mk_session_verify_invariants(const mk_session_t * sess)`（加读锁直接读取内存存储，零磁盘 IO）。
2. **`mk_session_save()` 不刷新滑窗，`mk_session_end_session()` 会强制将 `cur_day_` 加 1**
   - **现象**：短会话（< `window_k + evict_chunk` = 8 轮）如果直接调用 `mk_session_save()`，仍在 `recent_turns_` / `pending_flush_` 中的轮次不会触发抽取落盘；而调用 `mk_session_end_session()` 虽能刷新滑窗，但每次重启都会无条件将 `cur_day_` 递增 1。
   - **建议**：提供 `mk_status_t mk_session_flush(mk_session_t * sess, bool include_window)`，支持优雅关闭时在不推进逻辑天数的前提下刷新待抽取轮次。
3. **后台写线程异常仅滞后到 `drain()`/`save()` 才暴露，且会阻断 `mk_session_save()`**
   - **现象**：`Session::worker_loop` 仅保存首个未消费异常 `worker_err_`，且 `mk_session_save()` 内部先调用 `drain()`，一旦更早的某次写路径 LLM 请求短暂失败，后续 `mk_session_save()` 会直接返回错误而不落盘。
   - **当前绕过**：EchoBridge 定期保存和退出前先显式调用 `mk_session_drain()` 消费并统计写路径错误，再调用 `mk_session_save()`。
   - **建议**：在 `mk_session_t` 上提供原子错误计数查询或异步错误回调，并允许 `mk_session_save()` 在记录历史后台错误的同时仍可安全保存当前一致状态。
4. **`MemKernel/cpp/CMakeLists.txt` 强制依赖 Python 3.10+ 与 `nanobind`**
   - **现象**：即使宿主机只需要编译纯 C11 共享库 `memkernel` 与 `test_capi`（`--target memkernel test_capi`），CMake configure 阶段仍无条件执行 `find_package(Python)` 和 `find_package(nanobind CONFIG REQUIRED)`。
   - **建议**：增加 `option(MK_BUILD_PYTHON "Build Python nanobind bindings" ON)`，允许纯 C/C++ 嵌入方传入 `-DMK_BUILD_PYTHON=OFF` 跳过 Python/nanobind 依赖。
5. **中文语音 ASR 口语数字与 `provenance_check` + `sleep_style` `max_tokens=96` 提示**
   - **现象**：(a) `mk_ops.cpp` 中 `sleep_style` 固定 `max_tokens = 96`，若写路径模型默认开启思考（如未设 `reasoning_effort="none"` 的 OpenCode Go `deepseek-v4.1-flash`），96 token 会全部耗在推理链里导致 `finish_reason="length"` 且风格摘要永久为空；(b) `extract_hard_literals()` 的 `\b\d{3,}\b` 规则对中文语音 ASR 偏严——若 ASR 转写为汉字数字（如「五四三二一」）而 LLM 规范化为阿拉伯数字（`54321`），`check_hard_literal_provenance()` 会误判为幻觉而整条丢弃。
   - **建议**：(a) 在 `docs/c_api.md` 明确提示对支持推理的模型配置 `reasoning_effort="none"`，或将 `sleep_style` 的 `max_tokens` 适当放宽；(b) `check_hard_literal_provenance()` 对中文数字读法（零一二三四五六七八九十百千）与阿拉伯数字做等价匹配。

---

## 8. 升级到 v1.2.1（2026-12-23）

- **改动范围**：MemKernel v1.0.0 → v1.2.1（tag `v1.2.1`，`ae02efb`）只新增 C API，已有函数签名和结构体不变；`llama.cpp` 仍为 `1ca68f57c`。EchoBridge 的记忆逻辑没有改动，已有的 `memory.npz` 直接可用。
- **第 7 节的 5 条建议均已在 v1.1.0 中解决**：会话级 `pressure` / `verify_invariants`、`mk_session_flush()`、写入错误计数且不再阻断保存、`-DMK_BUILD_PYTHON=OFF`、中文数字等价匹配与更大的风格摘要 token 上限。
- **行为变化**：抽取结果不是合法 JSON 时，现在计入 `echobridge_memkernel_write_llm_errors_total`（以前静默丢失）。
- **JSON 模式**：EchoBridge 固定用 `json_schema_mode="strict"`，在 OpenCode Go 上正常。DeepSeek 官方 API 不支持 strict；若把 `ECHOBRIDGE_LLM_URL` 改为官方地址，需要先把它改成 `json_object`。

| 验证项（RTX 3070，Windows） | 结果 |
|---|---|
| MemKernel `test_capi` | 通过，快照哈希与官方文档一致 |
| 用新 DLL 读取线上 `memory.npz` | 通过，不变量正常 |
| `--memory-check write-persist`（保存、重启召回、坏档恢复） | 通过 |
| 跨会话语音记忆（真实 LLM） | 首轮 7/8；失败的 1 题是上游 HTTP 429，单独补测后答对 |
| 协议黑盒测试（单进程，278 项） | 277 passed, 1 skipped, 0 failed，23 分 27 秒 |
| 协议黑盒测试（默认双进程，279 项） | 278 passed, 1 skipped, 0 failed，9 分 28 秒 |

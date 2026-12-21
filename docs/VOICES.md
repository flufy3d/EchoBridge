# EchoBridge 多音色（Voice Registry）

EchoBridge 支持通过 `voices.json` 注册多个克隆音色，默认音色为 `mingyue_v1`。参考音频、参考文本与声纹/codec 缓存均存放在仓库外（例如 Windows `E:\EchoBridge\voices\mingyue\` 或 Linux `~/.cache/echobridge/voices/mingyue/`），不提交到 Git。

---

## 1. 默认音色示例

| voice id | 名字 | 描述 | 参考音频 |
|---|---|---|---|
| `mingyue_v1` | 月月 | 温暖自然，默认声线 | `candidate_3.wav` |
| `mingyue_xixi_v1` | 汐汐 | 明亮活泼，音调偏高 | `candidate_1.wav` |
| `mingyue_nuonuo_v1` | 糯糯 | 软糯温柔，音量偏轻 | `candidate_2.wav` |

---

## 2. Registry 加载优先级

`engine/src/voices.cpp` 按以下优先级加载音色表：

1. `ECHOBRIDGE_TTS_VOICE_REGISTRY`（显式文件路径）；
2. `<ECHOBRIDGE_TTS_VOICE_DIR>/voices.json`；
3. 无 registry 文件时，若 `candidate_1/2/3.wav` 与 `reference.txt` 均存在，自动注册上表三个音色；否则仅注册 `ECHOBRIDGE_TTS_VOICE_ID` 对应的单个默认音色。

相关环境变量（详见 `config/echobridge.example.env`）：

```env
ECHOBRIDGE_TTS_VOICE_ID=mingyue_v1
ECHOBRIDGE_TTS_VOICE_DIR=E:\EchoBridge\voices\mingyue
# 可选；留空即使用 <voice_dir>/voices.json
ECHOBRIDGE_TTS_VOICE_REGISTRY=
ECHOBRIDGE_TTS_REF_AUDIO=E:\EchoBridge\voices\mingyue\reference.wav
ECHOBRIDGE_TTS_REF_TEXT=E:\EchoBridge\voices\mingyue\reference.txt
```

---

## 3. `voices.json` 格式

模板见 [`config/voices.example.json`](../config/voices.example.json)：

```json
{
  "default": "mingyue_v1",
  "voices": [
    {
      "id": "mingyue_v1",
      "name": "月月",
      "description": "温暖自然，默认声线",
      "ref_audio": "candidate_3.wav",
      "ref_text_file": "reference.txt"
    }
  ]
}
```

- `id`：`^[a-z0-9_]{4,80}$`，必须唯一。
- `ref_audio` / `ref_text_file`：相对路径按 `voices.json` 所在目录解析；支持 `~` 与绝对路径（Windows 盘符路径与 POSIX 路径均可）。
- `ref_text` 可直接内联，优先级高于 `ref_text_file`。
- `default` 必须指向一个可用音色。

校验失败（坏 JSON、重复 ID、缺失参考文件等）不会导致服务崩溃：引擎记录 warning 并保留可用音色；默认音色不可用时自动回退到 `ECHOBRIDGE_TTS_VOICE_ID` + `ECHOBRIDGE_TTS_REF_AUDIO` / `ECHOBRIDGE_TTS_REF_TEXT`。

---

## 4. 会话选择与 `GET /voices`

客户端在 `session.create` 的 `session.audio.output.voice` 传入 `voice id`：

- 已知 id：使用该音色，`voice_fallback=false`；
- 未知 id：回退默认音色，`voice_fallback=true`；
- 空字符串或未传：使用默认音色，`voice_fallback=false`。

`session.created` 回显解析结果：

```json
{
  "session": {
    "voice": "mingyue_xixi_v1",
    "voice_name": "汐汐",
    "voice_fallback": false
  }
}
```

`GET /voices` 使用与 WebSocket 相同的 `Authorization: Bearer <token>`，返回公开音色列表（不含文件路径、token 或内部信息）：

```json
{
  "default": "mingyue_v1",
  "voices": [
    {"id": "mingyue_v1", "name": "月月", "description": "温暖自然，默认声线", "default": true}
  ]
}
```

---

## 5. 引擎内的声纹编码与缓存

- 启动时 `echobridge-server` 为每个注册音色解析参考音频与文本：
  1. 若同目录存在 `<voice_id>.voice.json` 且其 `ref_audio_sha256`、`id`、`ref_text` 与当前配置完全匹配，直接复用；
  2. 否则使用内置 Qwen3-TTS 声纹/音频编码器（`mmproj`）从 `ref_audio` 现场编码并缓存到磁盘（按参考音频、参考文本与 `mmproj` 元信息做 key）。
- TTS 音频 LRU 缓存按 `(voice_id, text)` 隔离，不同音色互不串音；固定问候语在启动时预热并 pin 在缓存中。

---

## 6. 生成参考音色与新增音色

```bash
# 离线使用 Qwen3-TTS-12Hz-1.7B-VoiceDesign 生成 3 个候选参考音频与 voices.json
python scripts/design_voice.py

# 仅扫描 candidate_*.wav 重建 voices.json（无需加载模型）
python scripts/build_voice_registry.py --dir E:\EchoBridge\voices\mingyue
python scripts/build_voice_registry.py --dir E:\EchoBridge\voices\mingyue --default-candidate 1
```

新增自定义音色步骤：

1. 将 5–10 s、清晰无削波的参考 WAV 放到仓库外的音色目录；
2. 在 `voices.json` 的 `voices` 数组中添加一条记录；
3. 重启 `echobridge-server`（Windows 重新启动计划任务 `EchoBridge Server`；Linux `systemctl --user restart echobridge-gateway`）；
4. 客户端通过 `GET /voices` 获取更新后的列表即可切换。

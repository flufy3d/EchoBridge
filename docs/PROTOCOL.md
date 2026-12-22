# EchoBridge Protocol & HTTP Contract

EchoBridge exposes a **Doubao-compatible Realtime WebSocket API** at `/echobridge/ws` plus operational HTTP endpoints on `127.0.0.1:18787` (by default).

---

## 1. HTTP Endpoints

| Method & Path | Auth | Purpose |
|---|---|---|
| `GET /` | None | Service name, version (`0.2.0`), and WebSocket path (`/echobridge/ws`). |
| `GET /healthz` | None | Liveness: `ok`, `service`, `version`, `uptime_s`, `rss_mb`, `active_session`. |
| `GET /readyz` | None | Readiness (200 when ready, 503 while loading/shutting down): per-worker status (`vad`, `asr`, `tts`, `preempt`, `memkernel` — including version, `models_ready`, `store_state`, `pressure`, `pending_queue`), per-engine VRAM, and whole-card GPU memory (`used_mb`, `free_mb`, `total_mb`). |
| `GET /metrics` | None | Prometheus text metrics (uptime, RSS, active sessions, ASR/TTS/LLM/preempt latencies and counters, plus MemKernel recall p50/p95, cache hit ratio, pause count/latency, pending write queue, store pressure, and write LLM errors). |
| `GET /voices` | Bearer token | Public voice registry (`default` + `voices[{id, name, description, default}]`). Never leaks file paths or secrets. |

---

## 2. WebSocket Transport & Auth

- **Endpoint**: `ws://127.0.0.1:18787/echobridge/ws` (or `wss://<host>.<tailnet>.ts.net:8443/echobridge/ws` behind Tailscale Serve).
- **Auth**: `Authorization: Bearer <ECHOBRIDGE_TOKEN>` header (query tokens are rejected).
- **Single-session policy**: Only one active device session at a time.
  - A connection from a **different** `device_id` while a session is active is rejected with WS close `1013` (Try Again Later).
  - A reconnect from the **same** `device_id` supersedes and cleanly tears down the prior session.
- **Graceful shutdown**: Server shutdown closes the active WebSocket with code `1012` (Service Restart).
- **Frame limits**: Deeply nested JSON frames beyond `kFrameMaxDepth` (1000) are rejected with close code `1007`.

---

## 3. Client → Server Events

| Event `type` | Key Fields | Behavior |
|---|---|---|
| `session.create` | `session.{model, instructions, audio.{input, output.voice}, tools}`, `extension.asr.extra.hotwords`, `extension.preempt.system_prompt`, `extension.lookup.tools` | Configures persona (`instructions` forwarded verbatim), voice, tools, optional ASR hotwords, and optional per-session Preempt system prompt (falls back to EchoBridge's neutral built-in prompt if omitted). `extension.lookup.tools` (`{tool name: filler sentence}`) marks the tools that only look something up (rule 9). Responds with `session.created`. |
| `input_audio_buffer.append` | `audio` (base64 PCM16, 16 kHz mono, 20 ms / 640 B frames) | Decoded and fed to Silero VAD & streaming ASR. In half-duplex mode (`ECHOBRIDGE_FULL_DUPLEX=0`), silence frames sent during playback do not trigger false turns. |
| `speech_text_buffer.append` | `speech_id`, `text` | Buffers TTS-only text (e.g. client greeting prefix) without calling LLM. |
| `speech_text_buffer.commit` | `speech_id`, `text` | Concatenates buffered + commit text and synthesizes a TTS-only response (no `response.output_text.delta` emitted). |
| `conversation.item.create` | `items[{type:"message", role:"tool", call_id, content:[{type:"input_text", text}]}]` | Delivers client-executed tool results; once all pending `call_id`s arrive, continues the LLM turn. Clients should also send results that arrive after `response.canceled`: those of an interrupted lookup are still used (rule 9), others are ignored. |
| `response.cancel` | `event_id`, optional `response_id`, `reason` | Immediately bumps generation, cancels active Preempt/LLM/TTS/tool wait, flushes the pacer, and sends `response.canceled`. `reason: "tap"` also drops interrupted lookups; `reason: "barge_in"` keeps them. |
| `session.close` | `event_id` | Cancels all upstream work, replies `session.closed`, and closes the socket. |

---

## 4. Server → Client Events

| Event `type` | Key Fields | Notes |
|---|---|---|
| `session.created` | `session.{id, voice, voice_name, voice_fallback}` | Sent once after `session.create`; clients must wait for this before starting audio I/O. |
| `conversation.item.input_audio_transcription.started` | — | Sent immediately on VAD speech onset (tells client to flush playback). Not sent for speech that starts while a full-duplex answer plays (rule 10). |
| `conversation.item.input_audio_transcription.delta` | `delta` | Optional incremental ASR text. |
| `conversation.item.input_audio_transcription.completed` | `transcript` | Sent **only** when final ASR text is non-empty. |
| `conversation.item.input_audio_transcription.failed` | `error`, optional `reason`, `retryable` | Sent for empty/too-short speech (`empty speech`) or ASR errors so client returns to LISTENING instead of hanging in THINKING. |
| `response.output_text.delta` | `delta` | Spoken reply content only (`reasoning_content` is never forwarded). |
| `response.output_audio.started` | — | Always emitted **before** the first `response.output_audio.delta`. |
| `response.output_audio.delta` | `delta` (base64 PCM16, 24 kHz mono, 20 ms / 960 B) | Paced on a monotonic 20 ms schedule with bounded queue and generation filtering. |
| `response.output_audio.done` | — | Sent after the final PCM chunk of the response. |
| `response.output_text.done` | `text` | Delayed until after `response.output_audio.done` when audio was sent (so interrupted turns are recorded accurately by clients). |
| `response.function_call_arguments.done` | `response_id`, `items[{call_id, name, arguments}]` | All tool calls for a hop are batched into one event. |
| `response.done` | `status` (`completed` / `failed`), optional `reason` | Always sent **after** `response.output_audio.done`; emitted exactly once per response. |
| `response.canceled` | — | Guarantees zero subsequent `output_audio.delta` frames for the canceled generation. |
| `session.closed` | — | Clean acknowledgment of `session.close`. |
| `error` | `error.message` | Reserved for fatal session errors only (clients treat `error` as connection-terminating). |

---

## 5. Turn Lifecycle & Invariants

### Normal Turn (with Pre-emptive Phrase Enabled)

```text
Client                                 echobridge-server
  | input_audio_buffer.append (20ms) -------->|
  |<--- transcription.started ----------------|  VAD onset
  | input_audio_buffer.append ... ----------->|  Speculative ASR (CUDA prio 0)
  |                                           |  VAD endpoint → Final ASR (CUDA prio -5)
  |<--- transcription.completed --------------|
  |                                           |  Parallel: Local Preempt (prio -4) + Cloud LLM
  |<--- response.output_audio.started --------|  First chunk (TTS prio -3, then -2)
  |<--- response.output_text.delta* ----------|  Preempt phrase + seamless deduplicated cloud reply
  |<--- response.output_audio.delta* ---------|  20ms paced 24 kHz PCM16
  |<--- response.output_audio.done -----------|
  |<--- response.output_text.done ------------|
  |<--- response.done ------------------------|
```

### Key Protocol Rules

1. **No empty `transcription.completed`**: Empty/noise utterances emit `transcription.failed` so clients return to LISTENING and no LLM turn runs.
2. **Strict audio ordering**: `response.output_audio.started` → `response.output_audio.delta*` → `response.output_audio.done` → `response.output_text.done` → `response.done`.
3. **Zero stale frames after cancel**: Every response increments a monotonic generation counter checked across LLM, Preempt, TTS, pacer, and WebSocket writer. Once `response.canceled` is emitted, no frame from the old generation can be sent.
4. **Greeting (`speech_text_buffer`)**: Merges `append` + `commit` by `speech_id`, skips LLM, skips `output_text.delta`, and serves directly from the pinned TTS cache when warm.
5. **Tool calling**: Client Volc-format tool declarations are converted to OpenAI `tools`; `ask_expert` is filtered out automatically (main LLM is already cloud LLM). Pending tool calls wait up to `ECHOBRIDGE_TOOL_TIMEOUT_S` (default 25 s); timeout emits `response.canceled` so clients clear pending tool state.
6. **Pre-emptive phrase (`ECHOBRIDGE_PREEMPT=1`)**: Runs a local Qwen3 model (e.g., Qwen3-1.7B Q4_K_M or Qwen3-0.6B Q4_K_M via `ECHOBRIDGE_PREEMPT_GGUF`) in parallel with the cloud LLM. Clients may optionally supply a persona-aligned preempt prompt via `extension.preempt.system_prompt` on `session.create` (KV-cached across turns; omitted falls back to EchoBridge's neutral default). If the local short phrase finishes before cloud content arrives and passes structural + content guardrails, it speaks immediately and `PhraseDedup` seamlessly strips any overlapping prefix from the cloud continuation. Set `ECHOBRIDGE_PREEMPT=0` to disable.
7. **Conversation history & long-term memory**: Recent turns and cross-session long-term memory both come from MemKernel v1.0.0 (greeting and `reasoning_content` excluded; an interrupted reply is kept as far as it was spoken, tool results are attached to the user turn, and a tool call without a result is recorded as unfinished), without changing any external WebSocket event or schema (see [`docs/MEMKERNEL.md`](MEMKERNEL.md)).
8. **TTS failure preservation**: If TTS fails mid-turn, the server briefly drains the remaining LLM text (up to `ECHOBRIDGE_TTS_FAILURE_DRAIN_S`, default 2 s), delivers `response.output_text.done`, preserves conversation/tool history, and finishes with `response.done(status="failed", reason="tts_unavailable")`.
9. **Lookups (`extension.lookup.tools`)**: When the model calls a lookup tool without a word of its own, the gateway speaks that tool's filler ("我查一下哦。"), so it is never said without a lookup behind it. When the user talks over the wait, the response is canceled but the call goes on for up to 120 s. Its result (or one that had arrived but was not told yet) goes into the next turn's request, or, once nobody has spoken for 1.2 s, is told in a response of its own (same events as a tool follow-up, no transcription event before it). A tap, a stop phrase and the end of the session drop it. Omit the extension to turn this off.
10. **Full-duplex barge-in**: A playing answer is canceled only once ASR has heard words in the segment; noise leaves it alone and sends nothing. A transcript that repeats what the answer is saying (the device's echo) is discarded, stop phrases excepted. The comparison is by text: a badly misheard echo still counts as the user, and a user who repeats the answer word for word while it plays is ignored.

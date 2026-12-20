#!/usr/bin/env python3
"""VAD timeline for the Phase 2 ASR latency replay (PHASE9 Phase 2 plan §4.4).

Pushes audio through the gateway's own ``echobridge.vad.SileroVAD`` (live
settings, passed explicitly; no env file is read) in 640-byte (20 ms) s16le
appends and records, per VAD segment, when ``started`` / ``early`` /
``resume`` / ``final`` fire and the exact PCM the gateway would hand to ASR.
A C++ replay tool replays the same stream in real time and calls its ASR
stream at these offsets.  CPU only (Silero ONNX); no GPU, no network.

Run (inside WSL)::

    CUDA_VISIBLE_DEVICES= PYTHONPATH=/mnt/e/Projects/EchoBridge/src \\
      ~/.venvs/echobridge/bin/python scripts/asr_vad_timeline.py [--sets bench4,fleurs100]

What the gateway does with each event (read from the code, not assumed)
------------------------------------------------------------------------
* ``vad.py:290-395`` ``SileroVAD.push``: Silero runs on 512-sample (1024 B,
  32 ms) windows cut from the appended bytes; with 640 B appends at most one
  window completes per append, so all events of one append come from one
  window.  ``early`` (``vad.py:359-387``) carries ``_trimmed_pcm(silence)``;
  ``final`` (``vad.py:389-394``, ``_final`` ``vad.py:419-436``) carries
  ``_trimmed_pcm(silence)`` and then ``reset()``s the VAD, which also drops
  the unconsumed bytes of the current append and the pre-roll.
* ``session.py:581-582`` ``early`` -> ``_start_speculative_asr(event)``
  (``session.py:803-820``): transcribes ``event.pcm`` (skipped if empty).
* ``session.py:583-584`` ``resume`` -> ``_discard_speculative_asr()``.
* ``session.py:585-622`` ``final``: if ``not event.pcm or speech_ms <
  vad_min_speech_ms`` -> ``asr_failed("empty speech")``, no ASR call
  (``session.py:595-604``).  Otherwise ``_take_speculative_asr``
  (``session.py:901-931``) reuses the speculative result whenever a
  speculative task exists for the same item, *without comparing PCM*; only if
  there is none (or its text is empty / it timed out) is ``event.pcm``
  transcribed (``session.py:620-622``).  So the ASR input of a segment is the
  PCM of its last ``early`` if no ``resume`` followed it, else the final PCM.
  This script records whether that early PCM is byte-identical to the final
  PCM (``early_pcm_equals_final``).

Streams
-------
* ``bench4``: ``bench_gateway.DEFAULT_WAVS``, each ``bench_gateway.read_wav``
  (resample to 16 kHz with audioop.ratecv when available + ``trim_silence``
  at |x| < 500 with 100 ms pad), ``limit_speech(4000)``, then only whole
  640 B frames (``bench_gateway.py:338`` drops a partial last frame), then 40
  zero frames = 800 ms (``bench_gateway.py:353-363``).
* ``fleurs100``: ``var/asr_eval/fleurs_cmn/manifest.jsonl`` order, raw WAV
  samples (16 kHz mono s16 required, as ``engine/src/wav.cpp`` requires),
  zero-padded to a 640 B multiple (``pad_bytes``; 0 for all 100 files today),
  then 1000 ms of zeros.
The exact replayed stream is written to ``stream/<set>/<wav_id>.s16le`` so a
replayer does not need to reimplement resampling or trimming.  One fresh VAD
state per stream (the half-duplex gateway resets the VAD at every response
boundary, ``session.py:1091-1112,1625``), idle (not playback) for every
segment.  That is exact for a stream's segments up to its first ASR'd final.
After it the live gateway starts a response (``session.py:992,1109``): in half
duplex the audio during the response is dropped (``session.py:543-546``), so
those later segments would not exist; in full duplex they are formed in
playback mode (start threshold 0.5, 300 ms pre-roll, ``vad.py:244-251,
317-319``) and their final is a barge-in.  Neither is modelled here: such
segments are marked ``after_final_in_stream`` so a replay can report them
apart.

Output: ``<out-dir>/<set>.jsonl`` (default out-dir
``var/asr_eval/vad_timeline``), one JSON object per VAD segment, in stream
order; ``<out-dir>/<set>.meta.json`` (settings, versions, summary).
All paths inside the JSONL are relative to ``<out-dir>`` (the JSONL's folder).

Units and conventions
---------------------
* Audio is 16 kHz mono s16le: 32 bytes per ms.  ``*_byte`` fields are byte
  offsets into the replayed stream file; every one of them is a multiple of
  128 (window/append grid), so ``*_ms = *_byte / 32`` is an exact integer.
* Append ``k`` (0-based) is ``stream[640k : 640k+640]``.  ``t_ms`` of an event
  is the stream offset at the END of the append that produced it:
  ``t_ms = 20 * (append_index + 1)``.  A real-time replayer that sends append
  ``k`` at wall time ``20k`` ms after start (bench_gateway pacing) sees the
  event right after that send, i.e. at wall ``t_ms - 20``; use one convention
  for every point (``last_loud_ms`` uses the same end-of-append convention).
* ``window_end_byte``: end of the 32 ms Silero window that produced the event
  (exact decision point, <= ``t_ms * 32``).

JSONL record (one per segment)
------------------------------
``set``            "bench4" | "fleurs100"
``wav_id``         bench4: WAV file stem (e.g. "phase5_turn"); fleurs: manifest ``id``
``wav``            source WAV, repo-relative
``segment``        0-based segment index within this stream; ``n_segments`` = count
``stream_pcm``     replayed stream (relative path), ``stream_sha1``, ``stream_bytes``,
                   ``stream_ms`` (whole stream incl. zero tail), ``audio_ms`` (part
                   before the appended zeros), ``tail_zero_ms`` (appended zeros incl. pad)
``item_id``        VAD item id ("item_<n>", per stream)
``segment_start_byte`` / ``segment_start_ms``
                   where the segment's untrimmed buffer (pre-roll) starts in the stream
``pre_roll_bytes`` pre-roll bytes taken at ``started`` (<= 800 ms; 800 ms minus the
                   unconsumed window tail, or less near stream start)
``carry_bytes``    bytes of a previous too-short segment prepended to this one
                   (``vad.py:296-300,322,427-435``); ``carry_from_segment`` = its
                   ``segment`` index or null.  Carry bytes are NOT contiguous with
                   the stream span below.
``started_ms``     ``t_ms`` of ``started``
``early_ms``       list of ``t_ms`` of every ``early``; ``resume_ms`` likewise
``final_ms``       ``t_ms`` of ``final`` (null if the stream ended first)
``final_reason``   "endpoint" (silence >= vad_endpoint_ms) | "max_speech"
                   (speech >= vad_max_speech_ms) | "unterminated" (no final)
``speech_ms``      ``VADEvent.speech_ms`` of the final (32 ms Silero windows >= threshold,
                   incl. carried speech)
``last_loud_ms``   end-of-append offset of the last 20 ms append with peak |x| > 500
                   (bench_gateway.py:349) between the segment start and the final append;
                   null if none.  ``stream_last_loud_ms``: same over the whole stream =
                   bench_gateway's ``t_speech_end`` for a turn.
``vad_floor_ms``   ``final_ms - last_loud_ms - vad_endpoint_ms``: the VAD part of
                   bench_gateway's "ASR after endpoint (est.)"; L_gw = vad_floor_ms + L_final
``too_short``      true if the session drops the final as "empty speech" (no ASR)
``after_final_in_stream`` true if an earlier segment of this stream went to ASR
                   (``asr_pcm_source`` != "none"): the live gateway would be in a
                   response by then, which this idle-VAD timeline does not model
``carried_into_next`` true if this segment's final PCM became the next segment's carry
``asr_pcm_source`` "early" (session reuses the speculative pass on the PCM of
                   ``events[asr_early_index]``), "final" (final PCM transcribed),
                   "none" (too short / unterminated)
``asr_early_index`` index into ``events`` of the reused early, else null
``early_pcm_equals_final`` for ``asr_pcm_source == "early"``: early PCM == final PCM
                   byte for byte; else null
``head_start_ms``  ``final_ms - t_ms(reused early)``, else null
``final_pcm``, ``final_pcm_sha1``, ``final_pcm_bytes``,
``final_pcm_stream_start_byte``, ``final_pcm_stream_end_byte``
                   copies of the final event's PCM fields (see below)
``checks``         ``segment_contiguous``: the VAD buffer equals
                   ``carry + stream[segment_start_byte : final window_end_byte]``;
                   ``pcm_maps_to_stream``: every early/final PCM equals
                   ``carry + stream[pcm_stream_start_byte : pcm_stream_end_byte]``
``events``         ordered list, each with ``kind``, ``t_ms``, ``append_index``,
                   ``window_end_byte``; plus
  - ``resume``: ``speech_ms`` (speech before this window, as in the VADEvent)
  - ``early`` / ``final``: ``speech_ms``, ``silence_ms`` (trailing silence counted
    by the VAD at that window), ``pcm`` (relative path of the raw s16le file the
    gateway would send), ``pcm_sha1``, ``pcm_bytes``, ``pcm_ms``,
    ``pcm_stream_start_byte`` / ``pcm_stream_end_byte`` (stream span of
    ``pcm[carry_bytes:]``; ``pcm = carry + stream[start:end]``); ``early`` also has
    ``followed_by_resume`` and ``same_pcm_as_final``; ``final`` has ``reason``.

The segment's audio so far at stream time t (ms), as the ASR replay feeds its
partials (``engine/tools/asr_bench.cpp --stream``)::

    live = carry + stream[final_pcm_stream_start_byte : 32*t]    (t <= final_ms)

``final_pcm`` is its prefix; past ``final_pcm_stream_end_byte`` it keeps
growing through the trailing silence, as the VAD buffer does.  Not modelled:
before 2.5 s of speech the live buffer still starts at segment_start_byte,
i.e. with the full pre-roll; the final drops the oldest pre-roll beyond 300 ms
once speech >= 2.5 s (vad.py:403-416).  The feed changes when partials run
(and so whether one is in flight at ``early``), not the final text.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import shutil
import sys
import time
import wave
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import bench_gateway as bg  # noqa: E402
from echobridge.config import Settings  # noqa: E402
from echobridge.vad import SileroVAD  # noqa: E402

FRAME_BYTES = 640  # one input_audio_buffer.append, 20 ms
FRAME_MS = 20
BYTES_PER_MS = 32  # 16 kHz mono s16le
LOUD_PEAK = 500  # bench_gateway.py:349
BENCH4_MAX_SPEECH_MS = 4000  # bench_gateway --max-speech-ms default (line 687)
BENCH4_TAIL_FRAMES = 40  # bench_gateway.py:354, 800 ms of zeros
FLEURS_TAIL_MS = 1000
FLEURS_DIR = ROOT / "var" / "asr_eval" / "fleurs_cmn"
DEFAULT_OUT = ROOT / "var" / "asr_eval" / "vad_timeline"

# Live gateway VAD values (PHASE9 Phase 2 plan §4.4), passed explicitly.  The
# env file is never read: it holds API keys.
LIVE_VAD: dict[str, Any] = {
    "vad_backend": "silero",
    "silero_start_threshold": 0.35,
    "silero_threshold": 0.5,
    "vad_endpoint_ms": 500,
    "vad_min_speech_ms": 250,
    "vad_pre_roll_ms": 800,
    "vad_start_ms": 64,
    "vad_start_gap_windows": 1,
    "vad_speculative_lead_ms": 150,
    "vad_speculative_long_lead_ms": 350,
    "vad_speculative_long_after_ms": 2500,
    "vad_tail_pad_ms": 100,
    "vad_short_carry_ms": 1000,
    "vad_max_speech_ms": 15_000,
    # Not in the live list this script was given; these are the code defaults
    # (config.py:95,100-101), passed explicitly so the record is complete.
    "vad_playback_pre_roll_ms": 300,
    "vad_long_pre_roll_ms": 300,
    "vad_long_pre_roll_after_ms": 2500,
    "vad_trace": False,
    "silero_model": None,
}
NOT_IN_LIVE_LIST = ("vad_playback_pre_roll_ms", "vad_long_pre_roll_ms", "vad_long_pre_roll_after_ms")


def sha1(data: bytes) -> str:
    return hashlib.sha1(data).hexdigest()


class TracingSileroVAD(SileroVAD):
    """``SileroVAD`` plus observation hooks; every decision is the parent's.

    Each hook calls the parent method and only records state: the absolute
    stream position of the window being judged, the pre-roll/carry taken at
    ``started``, the buffer length behind each trimmed PCM, and the final's
    reason.
    """

    def __init__(self, settings: Settings, model=None) -> None:
        super().__init__(settings, model=model)
        self.pushed_bytes = 0
        self.window_end_byte = 0
        self.started_log: list[dict[str, Any]] = []
        self.trim_log: list[dict[str, Any]] = []
        self.final_log: list[dict[str, Any]] = []

    def push(self, pcm: bytes):
        self.pushed_bytes += len(pcm)
        return super().push(pcm)

    def _probability(self, window: bytes) -> float:
        # vad.py:303-305 removes the window from _window before this call.
        self.window_end_byte = self.pushed_bytes - len(self._window)
        return super()._probability(window)

    def _pre_roll_pcm(self) -> bytes:
        pcm = super()._pre_roll_pcm()
        # Called only when a segment opens (vad.py:322), before carry is cleared.
        self.started_log.append(
            {
                "window_end_byte": self.window_end_byte,
                "pre_roll_bytes": len(pcm),
                "carry": bytes(self._carry),
            }
        )
        return pcm

    def _trimmed_pcm(self, silence_ms: int) -> bytes:
        pcm = super()._trimmed_pcm(silence_ms)
        self.trim_log.append(
            {
                "window_end_byte": self.window_end_byte,
                "segment_bytes": len(self._segment),
                "carry_bytes": self._segment_carry_bytes,
                "silence_ms": silence_ms,
                "pcm_bytes": len(pcm),
            }
        )
        return pcm

    def _final(self):
        if self._silence_ms >= self._settings.vad_endpoint_ms:
            reason = "endpoint"  # vad.py:389
        elif self._speech_ms >= self._settings.vad_max_speech_ms:
            reason = "max_speech"  # vad.py:392
        else:
            reason = "unknown"
        self.final_log.append({"reason": reason})
        return super()._final()


# --------------------------------------------------------------------------
# Streams
# --------------------------------------------------------------------------


def build_bench4() -> list[dict[str, Any]]:
    items = []
    for name in bg.DEFAULT_WAVS:
        path = ROOT / name
        pcm, _ = bg.read_wav(path)
        pcm = bg.limit_speech(pcm, BENCH4_MAX_SPEECH_MS)
        whole = (len(pcm) // FRAME_BYTES) * FRAME_BYTES  # bench_gateway.py:338
        speech = pcm[:whole]
        items.append(
            {
                "wav_id": path.stem,
                "wav": name,
                "bench_name": f"{path.name}@{len(pcm) // 32}ms",  # bench_gateway.py:482
                "stream": speech + b"\x00" * (FRAME_BYTES * BENCH4_TAIL_FRAMES),
                "audio_bytes": len(speech),
                "dropped_tail_bytes": len(pcm) - whole,
                "pad_bytes": 0,
            }
        )
    return items


def build_fleurs(limit: int) -> list[dict[str, Any]]:
    manifest = FLEURS_DIR / "manifest.jsonl"
    rows = [
        json.loads(line)
        for line in manifest.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if limit > 0:
        rows = rows[:limit]
    items = []
    for row in rows:
        path = FLEURS_DIR / row["wav"]
        with wave.open(str(path), "rb") as handle:
            fmt = (handle.getnchannels(), handle.getsampwidth(), handle.getframerate())
            frames = handle.readframes(handle.getnframes())
        if fmt != (1, 2, 16000):
            raise SystemExit(f"{path}: need 16 kHz mono s16, got {fmt}")
        pad = (-len(frames)) % FRAME_BYTES
        items.append(
            {
                "wav_id": str(row["id"]),
                "wav": str(path.relative_to(ROOT)),
                "stream": frames + b"\x00" * (pad + FLEURS_TAIL_MS * BYTES_PER_MS),
                "audio_bytes": len(frames),
                "dropped_tail_bytes": 0,
                "pad_bytes": pad,
            }
        )
    return items


# --------------------------------------------------------------------------
# Replay
# --------------------------------------------------------------------------


def replay(vad: TracingSileroVAD, stream: bytes) -> tuple[list[dict[str, Any]], np.ndarray]:
    """Push the stream in 640 B appends; return raw segments and loud flags."""
    n = len(stream) // FRAME_BYTES
    samples = np.frombuffer(stream[: n * FRAME_BYTES], dtype="<i2").astype(np.int32)
    loud = np.abs(samples).reshape(n, FRAME_BYTES // 2).max(axis=1) > LOUD_PEAK
    segments: list[dict[str, Any]] = []
    cur: dict[str, Any] | None = None
    for index in range(n):
        events = vad.push(stream[index * FRAME_BYTES : (index + 1) * FRAME_BYTES])
        t_ms = (index + 1) * FRAME_MS
        for ev in events:
            base = {"kind": ev.kind, "t_ms": t_ms, "append_index": index}
            if ev.kind == "started":
                if cur is not None:
                    raise RuntimeError("started while a segment is open")
                info = vad.started_log.pop(0)
                cur = {
                    "item_id": ev.item_id,
                    "start": info,
                    "events": [{**base, "window_end_byte": info["window_end_byte"]}],
                    "pcms": {},  # event index -> pcm bytes
                    "trims": {},  # event index -> trim info
                }
            elif ev.kind == "resume":
                assert cur is not None and ev.item_id == cur["item_id"]
                cur["events"].append(
                    {**base, "window_end_byte": vad.window_end_byte, "speech_ms": ev.speech_ms}
                )
            elif ev.kind in ("early", "final"):
                assert cur is not None and ev.item_id == cur["item_id"]
                trim = vad.trim_log.pop(0)
                record = {
                    **base,
                    "window_end_byte": trim["window_end_byte"],
                    "speech_ms": ev.speech_ms,
                    "silence_ms": trim["silence_ms"],
                }
                if ev.kind == "final":
                    record["reason"] = vad.final_log.pop(0)["reason"]
                k = len(cur["events"])
                cur["events"].append(record)
                cur["pcms"][k] = bytes(ev.pcm)
                cur["trims"][k] = trim
                if ev.kind == "final":
                    segments.append(cur)
                    cur = None
            else:
                raise RuntimeError(f"unexpected VAD event {ev.kind}")
    if cur is not None:
        cur["unterminated"] = True
        segments.append(cur)
    if vad.started_log or vad.trim_log or vad.final_log:
        raise RuntimeError("unconsumed VAD trace records")
    return segments, loud


def stream_span(trim: dict[str, Any], pcm: bytes, tail_pad_ms: int) -> tuple[int, int]:
    """Stream span of pcm[carry:], from the VAD buffer state behind the trim."""
    trim_ms = max(0, trim["silence_ms"] - tail_pad_ms)
    cut = min(trim["segment_bytes"], trim_ms * BYTES_PER_MS)  # vad.py:398-402
    end = trim["window_end_byte"] - cut
    start = end - (len(pcm) - trim["carry_bytes"])
    return start, end


def build_records(
    set_name: str,
    item: dict[str, Any],
    raw_segments: list[dict[str, Any]],
    loud: np.ndarray,
    settings: Settings,
    out_dir: Path,
    stream_rel: str,
) -> list[dict[str, Any]]:
    stream = item["stream"]
    loud_idx = np.flatnonzero(loud)
    stream_last_loud = int((loud_idx[-1] + 1) * FRAME_MS) if loud_idx.size else None
    records: list[dict[str, Any]] = []
    prev_final_pcms: list[bytes | None] = []
    prior_asr = False  # an earlier segment went to ASR: the live gateway would be in a response
    for seg_index, seg in enumerate(raw_segments):
        start_info = seg["start"]
        carry = start_info["carry"]
        carry_bytes = len(carry)
        segment_start = start_info["window_end_byte"] - start_info["pre_roll_bytes"]
        events = seg["events"]
        stem = f"pcm/{set_name}/{item['wav_id']}.s{seg_index:02d}"
        maps_ok = True
        contiguous = None
        final_k = None
        early_count = 0
        for k, ev in enumerate(events):
            if ev["kind"] not in ("early", "final"):
                continue
            pcm = seg["pcms"][k]
            trim = seg["trims"][k]
            if trim["carry_bytes"] != carry_bytes:
                maps_ok = False
            start, end = stream_span(trim, pcm, settings.vad_tail_pad_ms)
            ok = (
                0 <= start <= end <= len(stream)
                and pcm[:carry_bytes] == carry
                and stream[start:end] == pcm[carry_bytes:]
            )
            maps_ok = maps_ok and ok
            if ev["kind"] == "early":
                rel = f"{stem}.early{early_count}.s16le"
                early_count += 1
            else:
                rel = f"{stem}.final.s16le"
                final_k = k
                contiguous = (
                    trim["segment_bytes"] - carry_bytes
                    == trim["window_end_byte"] - segment_start
                )
            (out_dir / rel).write_bytes(pcm)
            ev.update(
                {
                    "pcm": rel,
                    "pcm_sha1": sha1(pcm),
                    "pcm_bytes": len(pcm),
                    "pcm_ms": len(pcm) // BYTES_PER_MS,
                    "pcm_stream_start_byte": start if ok else None,
                    "pcm_stream_end_byte": end if ok else None,
                }
            )
        final_pcm = seg["pcms"][final_k] if final_k is not None else None
        resume_after: list[int] = [k for k, ev in enumerate(events) if ev["kind"] == "resume"]
        for k, ev in enumerate(events):
            if ev["kind"] == "early":
                ev["followed_by_resume"] = any(r > k for r in resume_after)
                ev["same_pcm_as_final"] = (
                    seg["pcms"][k] == final_pcm if final_pcm is not None else None
                )
        final_ev = events[final_k] if final_k is not None else None
        speech_ms = final_ev["speech_ms"] if final_ev else None
        too_short = bool(
            final_ev is not None
            and (not final_pcm or speech_ms < settings.vad_min_speech_ms)  # session.py:595
        )
        # Session: the last early with no resume after it is reused at final.
        asr_source = "none"
        asr_early = None
        if final_ev is not None and not too_short:
            asr_source = "final"
            earlies = [k for k, ev in enumerate(events) if ev["kind"] == "early"]
            if earlies:
                last = earlies[-1]
                if not events[last]["followed_by_resume"] and seg["pcms"][last]:
                    asr_source = "early"
                    asr_early = last
        final_ms = final_ev["t_ms"] if final_ev else None
        last_append = final_ev["append_index"] if final_ev else len(loud) - 1
        first_append = segment_start // FRAME_BYTES
        seg_loud = loud_idx[(loud_idx >= first_append) & (loud_idx <= last_append)]
        last_loud = int((seg_loud[-1] + 1) * FRAME_MS) if seg_loud.size else None
        carry_from = None
        if carry_bytes:
            for j in range(len(prev_final_pcms) - 1, -1, -1):
                if prev_final_pcms[j] == carry:
                    carry_from = j
                    break
        assert segment_start % BYTES_PER_MS == 0
        record = {
            "set": set_name,
            "wav_id": item["wav_id"],
            "wav": item["wav"],
            "segment": seg_index,
            "n_segments": len(raw_segments),
            "stream_pcm": stream_rel,
            "stream_sha1": item["stream_sha1"],
            "stream_bytes": len(stream),
            "stream_ms": len(stream) // BYTES_PER_MS,
            "audio_ms": item["audio_bytes"] // BYTES_PER_MS,
            "tail_zero_ms": (len(stream) - item["audio_bytes"]) // BYTES_PER_MS,
            "item_id": seg["item_id"],
            "segment_start_byte": segment_start,
            "segment_start_ms": segment_start // BYTES_PER_MS,
            "pre_roll_bytes": start_info["pre_roll_bytes"],
            "carry_bytes": carry_bytes,
            "carry_from_segment": carry_from,
            "started_ms": events[0]["t_ms"],
            "early_ms": [ev["t_ms"] for ev in events if ev["kind"] == "early"],
            "resume_ms": [ev["t_ms"] for ev in events if ev["kind"] == "resume"],
            "final_ms": final_ms,
            "final_reason": final_ev["reason"] if final_ev else "unterminated",
            "speech_ms": speech_ms,
            "last_loud_ms": last_loud,
            "stream_last_loud_ms": stream_last_loud,
            "vad_floor_ms": (
                final_ms - last_loud - settings.vad_endpoint_ms
                if final_ms is not None and last_loud is not None
                else None
            ),
            "too_short": too_short,
            "after_final_in_stream": prior_asr,
            "carried_into_next": False,
            "asr_pcm_source": asr_source,
            "asr_early_index": asr_early,
            "early_pcm_equals_final": (
                seg["pcms"][asr_early] == final_pcm if asr_early is not None else None
            ),
            "head_start_ms": (
                final_ms - events[asr_early]["t_ms"] if asr_early is not None else None
            ),
            "final_pcm": final_ev["pcm"] if final_ev else None,
            "final_pcm_sha1": final_ev["pcm_sha1"] if final_ev else None,
            "final_pcm_bytes": final_ev["pcm_bytes"] if final_ev else None,
            "final_pcm_stream_start_byte": final_ev["pcm_stream_start_byte"] if final_ev else None,
            "final_pcm_stream_end_byte": final_ev["pcm_stream_end_byte"] if final_ev else None,
            "checks": {"segment_contiguous": contiguous, "pcm_maps_to_stream": maps_ok},
            "events": events,
        }
        if carry_from is not None:
            records[carry_from]["carried_into_next"] = True
        records.append(record)
        prev_final_pcms.append(final_pcm)
        prior_asr = prior_asr or asr_source != "none"
    return records


# --------------------------------------------------------------------------
# Summary
# --------------------------------------------------------------------------


def dist(values: list[float]) -> dict[str, Any]:
    present = [v for v in values if v is not None]
    if not present:
        return {"n": 0}
    return {
        "n": len(present),
        "min": min(present),
        "p50": bg.percentile(present, 50),
        "p90": bg.percentile(present, 90),
        "max": max(present),
    }


def summarize(set_name: str, items: list[dict[str, Any]], records: list[dict[str, Any]]) -> dict[str, Any]:
    finals = [r for r in records if r["final_ms"] is not None]
    earlies = [ev for r in records for ev in r["events"] if ev["kind"] == "early"]
    resumes = [ev for r in records for ev in r["events"] if ev["kind"] == "resume"]
    reused = [r for r in records if r["asr_pcm_source"] == "early"]
    unresumed_early = [ev for ev in earlies if not ev["followed_by_resume"]]
    resumed_early = [ev for ev in earlies if ev["followed_by_resume"]]
    per_stream: dict[str, int] = {}
    for r in records:
        per_stream[r["wav_id"]] = per_stream.get(r["wav_id"], 0) + 1
    seg_hist: dict[int, int] = {}
    for item in items:
        count = per_stream.get(item["wav_id"], 0)
        seg_hist[count] = seg_hist.get(count, 0) + 1
    asr_segments = [r for r in records if r["asr_pcm_source"] in ("early", "final")]
    return {
        "set": set_name,
        "streams": len(items),
        "segments": len(records),
        "segments_per_stream": {str(k): v for k, v in sorted(seg_hist.items())},
        "final_reason": {
            reason: sum(1 for r in records if r["final_reason"] == reason)
            for reason in ("endpoint", "max_speech", "unterminated", "unknown")
        },
        "too_short": sum(1 for r in records if r["too_short"]),
        "asr_segments_after_final_in_stream": sum(1 for r in asr_segments if r["after_final_in_stream"]),
        "carried_into_next": sum(1 for r in records if r["carried_into_next"]),
        "segments_with_carry": sum(1 for r in records if r["carry_bytes"]),
        "early_events": len(earlies),
        "resume_events": len(resumes),
        "segments_with_resume": sum(1 for r in records if r["resume_ms"]),
        "asr_pcm_source": {
            src: sum(1 for r in records if r["asr_pcm_source"] == src)
            for src in ("early", "final", "none")
        },
        "early_without_resume_equals_final": f"{sum(1 for ev in unresumed_early if ev['same_pcm_as_final'])}/{len(unresumed_early)}",
        "early_resumed_equals_final": f"{sum(1 for ev in resumed_early if ev['same_pcm_as_final'])}/{len(resumed_early)}",
        "reused_early_equals_final": f"{sum(1 for r in reused if r['early_pcm_equals_final'])}/{len(reused)}",
        "checks_pcm_maps_to_stream": f"{sum(1 for r in records if r['checks']['pcm_maps_to_stream'])}/{len(records)}",
        "checks_segment_contiguous": f"{sum(1 for r in finals if r['checks']['segment_contiguous'])}/{len(finals)}",
        "head_start_ms": dist([r["head_start_ms"] for r in reused]),
        "speech_ms_asr_segments": dist([r["speech_ms"] for r in asr_segments]),
        "final_pcm_ms_asr_segments": dist([r["final_pcm_bytes"] // BYTES_PER_MS for r in asr_segments]),
        "vad_floor_ms_last_segment_per_stream": dist(
            [
                r["vad_floor_ms"]
                for r in records
                if r["segment"] == r["n_segments"] - 1 and r["final_reason"] == "endpoint"
            ]
        ),
    }


def print_summary(summary: dict[str, Any], records: list[dict[str, Any]]) -> None:
    s = summary
    print(f"[{s['set']}] streams={s['streams']} segments={s['segments']} "
          f"segments/stream={s['segments_per_stream']} final_reason={s['final_reason']}")
    print(f"  too_short={s['too_short']} asr_after_final_in_stream={s['asr_segments_after_final_in_stream']} "
          f"carried_into_next={s['carried_into_next']} "
          f"with_carry={s['segments_with_carry']} early={s['early_events']} "
          f"resume={s['resume_events']} (segments with resume {s['segments_with_resume']})")
    print(f"  asr_pcm_source={s['asr_pcm_source']}  early(no resume)==final: "
          f"{s['early_without_resume_equals_final']}  early(resumed)==final: "
          f"{s['early_resumed_equals_final']}  reused early==final: {s['reused_early_equals_final']}")
    print(f"  checks: pcm_maps_to_stream {s['checks_pcm_maps_to_stream']}, "
          f"segment_contiguous {s['checks_segment_contiguous']}")
    print(f"  head_start_ms {s['head_start_ms']}")
    print(f"  speech_ms {s['speech_ms_asr_segments']}  final_pcm_ms {s['final_pcm_ms_asr_segments']}")
    print(f"  vad_floor_ms (last segment of each stream, endpoint) {s['vad_floor_ms_last_segment_per_stream']}")
    if s["set"] == "bench4":
        for r in records:
            print(
                f"    {r['wav_id']}#{r['segment']} audio={r['audio_ms']}ms started={r['started_ms']} "
                f"early={r['early_ms']} resume={r['resume_ms']} final={r['final_ms']}({r['final_reason']}) "
                f"speech={r['speech_ms']} last_loud={r['last_loud_ms']} floor={r['vad_floor_ms']} "
                f"asr={r['asr_pcm_source']} pcm={r['final_pcm_bytes'] // BYTES_PER_MS if r['final_pcm_bytes'] is not None else None}ms "
                f"span=[{r['final_pcm_stream_start_byte']},{r['final_pcm_stream_end_byte']})"
            )


# --------------------------------------------------------------------------


def versions() -> dict[str, str]:
    out = {"python": sys.version.split()[0]}
    for pkg in ("silero-vad", "onnxruntime", "torch", "numpy"):
        try:
            out[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            out[pkg] = "absent"
    try:
        import audioop  # noqa: F401

        out["bench_gateway_resampler"] = "audioop.ratecv"
    except ImportError:
        out["bench_gateway_resampler"] = "linear (bench_gateway fallback)"
    return out


def run_set(set_name: str, args: argparse.Namespace, settings: Settings, shared: dict[str, Any]) -> dict[str, Any]:
    out_dir: Path = args.out_dir
    items = build_bench4() if set_name == "bench4" else build_fleurs(args.limit)
    for sub in ("pcm", "stream"):
        target = out_dir / sub / set_name
        if target.exists():
            shutil.rmtree(target)
        target.mkdir(parents=True)
    records: list[dict[str, Any]] = []
    started = time.perf_counter()
    for item in items:
        vad = TracingSileroVAD(settings, model=shared.get("model"))
        shared.setdefault("model", vad._model)
        stream = item["stream"]
        item["stream_sha1"] = sha1(stream)
        stream_rel = f"stream/{set_name}/{item['wav_id']}.s16le"
        (out_dir / stream_rel).write_bytes(stream)
        raw, loud = replay(vad, stream)
        records.extend(build_records(set_name, item, raw, loud, settings, out_dir, stream_rel))
    elapsed = time.perf_counter() - started
    jsonl = out_dir / f"{set_name}.jsonl"
    with jsonl.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    summary = summarize(set_name, items, records)
    meta = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "command": " ".join(sys.argv),
        "set": set_name,
        "jsonl": jsonl.name,
        "jsonl_sha1": sha1(jsonl.read_bytes()),
        "replay_s": round(elapsed, 1),
        "frame_bytes": FRAME_BYTES,
        "sample_rate": 16000,
        "streams": [
            {
                "wav_id": item["wav_id"],
                "wav": item["wav"],
                **({"bench_name": item["bench_name"]} if "bench_name" in item else {}),
                "stream_pcm": f"stream/{set_name}/{item['wav_id']}.s16le",
                "stream_sha1": item["stream_sha1"],
                "audio_bytes": item["audio_bytes"],
                "pad_bytes": item["pad_bytes"],
                "dropped_tail_bytes": item["dropped_tail_bytes"],
                "stream_bytes": len(item["stream"]),
            }
            for item in items
        ],
        "settings_vad": {k: v for k, v in asdict(settings).items() if k.startswith(("vad_", "silero_"))},
        "settings_not_in_live_list": list(NOT_IN_LIVE_LIST),
        "settings_differing_from_code_default": {
            k: {"live": v, "code_default": getattr(Settings(), k)}
            for k, v in LIVE_VAD.items()
            if getattr(Settings(), k) != v
        },
        "versions": versions(),
        "summary": summary,
    }
    (out_dir / f"{set_name}.meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"wrote {jsonl} ({len(records)} segments, replay {elapsed:.1f} s, sha1 {meta['jsonl_sha1'][:12]})")
    print_summary(summary, records)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--sets", default="bench4,fleurs100", help="comma list: bench4, fleurs100")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--limit", type=int, default=0, help="fleurs100: first N files only (0 = all)")
    args = parser.parse_args()
    args.out_dir = args.out_dir.resolve()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    settings = Settings(**LIVE_VAD)
    defaults = Settings()
    print("live VAD settings (explicit; env file not read):")
    for key, value in LIVE_VAD.items():
        note = "" if getattr(defaults, key) == value else f"   (code default {getattr(defaults, key)!r})"
        extra = "   [not in the live list: code default]" if key in NOT_IN_LIVE_LIST else ""
        print(f"  {key} = {value!r}{note}{extra}")
    shared: dict[str, Any] = {}
    bad = 0
    for set_name in [s.strip() for s in args.sets.split(",") if s.strip()]:
        if set_name not in ("bench4", "fleurs100"):
            raise SystemExit(f"unknown set {set_name}")
        summary = run_set(set_name, args, settings, shared)
        n = summary["segments"]
        if not summary["checks_pcm_maps_to_stream"].startswith(f"{n}/"):
            bad += 1
        if summary["final_reason"]["unknown"]:
            bad += 1
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())

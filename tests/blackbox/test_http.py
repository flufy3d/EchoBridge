"""HTTP surface of the gateway: /healthz, /readyz, /metrics, /voices, / and the
voice registry that /voices publishes.

What is frozen here is what the Android app, the deploy scripts
(deploy/watchdog.sh, deploy/asr-probe.sh, deploy/status.sh,
deploy/windows/echobridge-wsl-watchdog.ps1) and operators rely on:

* /healthz, /readyz, /metrics and / need no token and answer within the
  3 s ``curl --max-time 3`` the scripts use;
* /healthz is JSON with ``ok``, ``service``, ``version`` and ``active``:
  ``active`` is JSON ``null`` while idle, serialised compactly as
  ``"active":null`` (asr-probe.sh greps for that substring), and a non-empty
  object while a session is connected (the Windows watchdog defers on it);
* /readyz is JSON, 200 with ``ok: true`` and ``workers.asr.ok`` /
  ``workers.tts.ok`` true when ready (the Windows watchdog reads
  ``workers.tts.ok``).  Worker URLs, probe latencies and other fields are not
  frozen and additive fields are allowed;
* /metrics is Prometheus text with ``echobridge_up``, ``echobridge_uptime_seconds``,
  ``echobridge_rss_mb`` and ``echobridge_active_session`` (docs/DEPLOY.md);
* /voices needs the Bearer token and returns ``{default, voices:[{id, name,
  description, default}]}`` without file paths;
* the registry file format and fallbacks documented in docs/VOICES.md.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import httpx
import pytest

from .harness import BB_TOKEN, PLAIN_HTTP, Gateway, Reply, Ws, load_pcm16k, read_env_file

AUTH = {"Authorization": f"Bearer {BB_TOKEN}"}

# deploy/watchdog.sh, asr-probe.sh and status.sh use ``curl --max-time 3``
# (asr-probe.sh even 2 s for /healthz); the Windows watchdog uses 5 s.
SCRIPT_TIMEOUT_S = 3.0

VOICE_KEYS = {"id", "name", "description", "default"}


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _get(gw: Gateway, path: str, headers: dict[str, str] | None = None,
         timeout: float = 10.0) -> tuple[httpx.Response, float]:
    t0 = time.monotonic()
    r = httpx.get(gw.base_url + path, headers=headers, timeout=timeout, **PLAIN_HTTP)
    return r, time.monotonic() - t0


async def _aget(gw: Gateway, path: str, headers: dict[str, str] | None = None,
                timeout: float = 10.0) -> tuple[httpx.Response, float]:
    """One request on a fresh connection, like ``curl`` in the deploy scripts."""
    async with httpx.AsyncClient(timeout=timeout, **PLAIN_HTTP) as client:
        t0 = time.monotonic()
        r = await client.get(gw.base_url + path, headers=headers)
        return r, time.monotonic() - t0


async def _healthz_until(gw: Gateway, pred: Callable[[dict[str, Any]], bool],
                         timeout: float = 10.0) -> httpx.Response:
    """Poll /healthz until ``pred(body)`` holds; returns the last response."""
    deadline = time.monotonic() + timeout
    while True:
        r, _ = await _aget(gw, "/healthz")
        if pred(r.json()) or time.monotonic() > deadline:
            return r
        await asyncio.sleep(0.1)


def _is_json(r: httpx.Response) -> bool:
    return r.headers.get("content-type", "").split(";")[0].strip().lower() == "application/json"


_SAMPLE = re.compile(
    r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(\{[^}]*\})?[ \t]+(\S+)(?:[ \t]+-?\d+)?$"
)


def _parse_metrics(text: str) -> dict[str, list[tuple[str, float]]]:
    """Minimal Prometheus text-format parser (comments, samples, labels)."""
    series: dict[str, list[tuple[str, float]]] = {}
    for line in text.split("\n"):
        if not line.strip() or line.startswith("#"):
            continue
        m = _SAMPLE.match(line)
        assert m, f"not a Prometheus sample line: {line!r}"
        series.setdefault(m.group(1), []).append((m.group(2) or "", float(m.group(3))))
    return series


def _gauge(series: dict[str, list[tuple[str, float]]], name: str) -> float:
    assert name in series, f"/metrics lacks {name}; has {sorted(series)}"
    assert len(series[name]) == 1, f"{name} has several samples: {series[name]}"
    return series[name][0][1]


async def _active_gauge(gw: Gateway) -> float:
    r, _ = await _aget(gw, "/metrics")
    assert r.status_code == 200
    return _gauge(_parse_metrics(r.text), "echobridge_active_session")


def _voices(gw: Gateway) -> dict[str, Any]:
    r, _ = _get(gw, "/voices", headers=AUTH)
    assert r.status_code == 200, r.text
    assert _is_json(r), r.headers.get("content-type")
    body = r.json()
    _check_voices_shape(body)
    return body


def _voices_without_models(start_gateway, overrides: dict[str, str]) -> dict[str, Any]:
    """/voices of a gateway with those settings, which is killed while it still loads its models.

    It must not see the GPU: on Windows the kill can fault the NVIDIA driver (TDR), which takes down
    the gateway of the other test worker."""
    return _voices(start_gateway({**overrides, "CUDA_VISIBLE_DEVICES": "-1"}, wait="healthz"))


def _check_voices_shape(body: dict[str, Any]) -> None:
    assert isinstance(body, dict)
    assert isinstance(body.get("default"), str) and body["default"]
    voices = body.get("voices")
    assert isinstance(voices, list) and voices, body
    for v in voices:
        assert isinstance(v, dict) and VOICE_KEYS <= set(v), v
        assert isinstance(v["id"], str) and v["id"]
        assert isinstance(v["name"], str) and v["name"]
        assert isinstance(v["description"], str)
        assert isinstance(v["default"], bool)
    ids = [v["id"] for v in voices]
    assert len(set(ids)) == len(ids), f"duplicate voice ids: {ids}"
    defaults = [v["id"] for v in voices if v["default"]]
    assert defaults == [body["default"]], f"default={body['default']!r} flagged={defaults}"


def _summary(body: dict[str, Any]) -> list[tuple[str, str, str, bool]]:
    return [(v["id"], v["name"], v["description"], v["default"]) for v in body["voices"]]


# -- voice registry fixtures -------------------------------------------------


def _deploy_value(key: str, default: str) -> str:
    """A setting as the harness passes it to the gateway (env file wins)."""
    env = read_env_file(os.environ.get("ECHOBRIDGE_BB_ENV_FILE", "~/.config/echobridge/echobridge.env"))
    return env.get(key) or os.environ.get(key) or default


@dataclass
class RefVoice:
    audio: Path
    text: str


@pytest.fixture(scope="module")
def ref_voice() -> RefVoice:
    """The deployment's reference voice, reused as audio for test voices so the
    real TTS worker gets a usable clone reference while the gateway warms up."""
    audio = Path(os.path.expanduser(_deploy_value(
        "ECHOBRIDGE_TTS_REF_AUDIO", "~/.cache/echobridge/voices/mingyue/reference.wav")))
    text_path = Path(os.path.expanduser(_deploy_value(
        "ECHOBRIDGE_TTS_REF_TEXT", "~/.cache/echobridge/voices/mingyue/reference.txt")))
    if not audio.is_file() or not text_path.is_file():
        pytest.skip("deployment reference voice (TTS_REF_AUDIO/TTS_REF_TEXT) not found")
    text = text_path.read_text(encoding="utf-8").strip()
    if not text:
        pytest.skip("deployment reference text is empty")
    return RefVoice(audio, text)


def _write_json(path: Path, payload: Any) -> Path:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def _tilde_path(p: Path) -> str | None:
    """``p`` spelled as ``~/...`` if it lives under $HOME."""
    try:
        rel = Path(os.path.abspath(p)).relative_to(Path(os.path.abspath(Path.home())))
    except ValueError:
        return None
    return "~/" + rel.as_posix()


@pytest.fixture(scope="module")
def fallback_registry(tmp_path_factory, ref_voice) -> dict[str, str]:
    """A registry whose ``default`` names no listed voice, plus a legacy voice."""
    d = tmp_path_factory.mktemp("voices-fallback")
    shutil.copy(ref_voice.audio, d / "alpha.wav")
    shutil.copy(ref_voice.audio, d / "beta.wav")
    shutil.copy(ref_voice.audio, d / "legacy.wav")
    (d / "legacy.txt").write_text(ref_voice.text, encoding="utf-8")
    registry = _write_json(d / "voices.json", {
        "default": "bogus_voice",
        "voices": [
            {"id": "alpha_voice_v1", "name": "阿尔法", "description": "a",
             "ref_audio": "alpha.wav", "ref_text": ref_voice.text},
            {"id": "beta_voice_v1", "name": "贝塔", "description": "b",
             "ref_audio": "beta.wav", "ref_text": ref_voice.text},
        ],
    })
    return {
        "ECHOBRIDGE_TTS_VOICE_REGISTRY": str(registry),
        "ECHOBRIDGE_TTS_REF_AUDIO": str(d / "legacy.wav"),
        "ECHOBRIDGE_TTS_REF_TEXT": str(d / "legacy.txt"),
        "missing_audio": str(d / "no-such-legacy.wav"),
    }


# ---------------------------------------------------------------------------
# default gateway: liveness / readiness / metrics / index
# ---------------------------------------------------------------------------


def test_ops_endpoints_need_no_token_and_answer_fast(gateway):
    """deploy-status-sh, deploy-watchdog-sh: the deploy scripts curl /healthz,
    /readyz and /metrics with ``-f --max-time 3`` and no credentials, so each
    answers 2xx within 3 s without a token."""
    for path in ("/healthz", "/readyz", "/metrics"):
        r, dt = _get(gateway, path, timeout=SCRIPT_TIMEOUT_S + 2)
        assert 200 <= r.status_code < 300, f"{path}: {r.status_code} {r.text[:200]}"
        assert dt < SCRIPT_TIMEOUT_S, f"{path} took {dt:.2f}s"


async def test_healthz_idle_shape_and_compact_active_null(gateway):
    """http-healthz, deploy-asr-probe-active-null: idle /healthz is a JSON object
    with ok:true, service and version strings and active:null, serialised with
    the exact substring '"active":null' that deploy/asr-probe.sh matches."""
    r = await _healthz_until(gateway, lambda b: b.get("active") is None)
    assert r.status_code == 200
    assert _is_json(r), r.headers.get("content-type")
    body = r.json()
    assert body["ok"] is True
    assert isinstance(body.get("service"), str) and body["service"]
    assert isinstance(body.get("version"), str) and body["version"]
    assert "active" in body and body["active"] is None
    assert '"active":null' in r.text, r.text


def test_readyz_ready_shape(gateway):
    """deploy-windows-watchdog, deploy-status-sh: when the pipeline is ready,
    /readyz is JSON 200 with ok:true and an entry per model worker whose ok is
    true.  The Windows watchdog reads ready.ok and ready.workers.tts.ok via
    Invoke-RestMethod, which only parses an application/json body."""
    r, dt = _get(gateway, "/readyz", timeout=SCRIPT_TIMEOUT_S + 2)
    assert r.status_code == 200, r.text[:300]
    assert dt < SCRIPT_TIMEOUT_S, f"/readyz took {dt:.2f}s"
    assert _is_json(r), r.headers.get("content-type")
    body = r.json()
    assert body["ok"] is True
    workers = body.get("workers")
    assert isinstance(workers, dict), body
    for name in ("asr", "tts"):
        assert isinstance(workers.get(name), dict), f"workers lacks {name}: {sorted(workers)}"
        assert workers[name].get("ok") is True, workers[name]
    # ok is the conjunction of the worker entries.
    for name, entry in workers.items():
        if isinstance(entry, dict) and "ok" in entry:
            assert entry["ok"] is True, f"ready but workers.{name}.ok is {entry['ok']!r}"


def test_metrics_core_series(gateway):
    """http-metrics-core: /metrics is Prometheus text (text/plain, newline
    terminated) with echobridge_up 1, echobridge_uptime_seconds,
    echobridge_rss_mb and echobridge_active_session 0 while idle."""
    r1, _ = _get(gateway, "/metrics")
    assert r1.status_code == 200
    assert r1.headers.get("content-type", "").lower().startswith("text/plain"), r1.headers.get("content-type")
    assert r1.text.endswith("\n")
    s1 = _parse_metrics(r1.text)
    assert _gauge(s1, "echobridge_up") == 1
    up1 = _gauge(s1, "echobridge_uptime_seconds")
    assert up1 >= 0
    assert _gauge(s1, "echobridge_rss_mb") > 0
    assert _gauge(s1, "echobridge_active_session") in (0, 1)
    time.sleep(1.1)
    r2, _ = _get(gateway, "/metrics")
    up2 = _gauge(_parse_metrics(r2.text), "echobridge_uptime_seconds")
    assert up2 >= up1 + 0.5, f"uptime did not advance: {up1} -> {up2}"


async def test_metrics_active_session_idle_is_zero(gateway):
    """http-metrics-core: echobridge_active_session is 0 when no client is
    connected."""
    await _healthz_until(gateway, lambda b: b.get("active") is None)
    assert await _active_gauge(gateway) == 0


def test_index_advertises_endpoints(gateway):
    """http-index: GET / is JSON naming the service, its version and the paths
    of the WebSocket, /voices, /healthz, /readyz and /metrics; the advertised
    HTTP paths work.  probe is null (or absent) when ENABLE_PROBE=0."""
    r, _ = _get(gateway, "/")
    assert r.status_code == 200
    assert _is_json(r), r.headers.get("content-type")
    body = r.json()
    assert body["name"] == "EchoBridge"
    assert isinstance(body.get("version"), str) and body["version"]
    assert body["ws"] == "/echobridge/ws"
    assert body["voices"] == "/voices"
    assert body["health"] == "/healthz"
    assert body["ready"] == "/readyz"
    assert body["metrics"] == "/metrics"
    assert body.get("probe") is None
    health, _ = _get(gateway, body["health"])
    assert health.json()["version"] == body["version"]
    for key in ("ready", "metrics"):
        assert _get(gateway, body[key])[0].status_code == 200, key
    assert _get(gateway, body["voices"], headers=AUTH)[0].status_code == 200


# ---------------------------------------------------------------------------
# /healthz and /metrics while a client is connected
# ---------------------------------------------------------------------------


async def test_healthz_and_metrics_track_a_connected_session(gateway):
    """deploy-windows-watchdog, deploy-asr-probe-active-null, http-healthz,
    http-metrics-core: with a session open, /healthz.active is a non-empty
    object (so the '"active":null' substring is absent and the Windows watchdog
    defers) and echobridge_active_session is 1; after the client disconnects
    both return to null / 0 promptly."""
    await _healthz_until(gateway, lambda b: b.get("active") is None)
    ws = await Ws.connect(gateway)
    try:
        await ws.session_create()
        r = await _healthz_until(gateway, lambda b: b.get("active") is not None, timeout=5)
        assert r.status_code == 200
        body = r.json()
        assert body["ok"] is True
        assert isinstance(body["active"], dict) and body["active"], body
        assert '"active":null' not in r.text
        assert await _active_gauge(gateway) == 1
    finally:
        await ws.close()
    t0 = time.monotonic()
    r = await _healthz_until(gateway, lambda b: b.get("active") is None, timeout=5)
    assert r.json()["active"] is None, f"active not released {time.monotonic() - t0:.1f}s after close: {r.text}"
    assert '"active":null' in r.text
    assert await _active_gauge(gateway) == 0


@pytest.mark.slow
async def test_healthz_stays_live_during_a_spoken_turn(gateway, ws, fake_llm):
    """deploy-watchdog-sh, deploy-asr-probe-active-null, deploy-windows-watchdog:
    while a turn is being transcribed, answered and spoken, /healthz keeps
    answering 200 within the watchdog's 3 s and reports the session as active
    (never '"active":null')."""
    fake_llm.script(Reply(text="好的，我给你讲一个小故事。从前有一座山，山里有一座庙，庙里有个老和尚在给小和尚讲故事。"))
    await ws.session_create()
    n = ws.index()
    speaking = asyncio.create_task(ws.say(load_pcm16k("blackbox-audio/question.wav")))
    samples: list[tuple[int, float, Any, str, bool]] = []
    deadline = time.monotonic() + 90
    try:
        while time.monotonic() < deadline:
            # A response has no "created" event; it begins with its first
            # response.* event (text delta or audio started).
            in_response = any(e.type.startswith("response.") for e in ws.events[n:])
            r, dt = await _aget(gateway, "/healthz", timeout=SCRIPT_TIMEOUT_S + 2)
            samples.append((r.status_code, dt, r.json().get("active"), r.text, in_response))
            if any(e.type in ("response.done", "response.canceled") for e in ws.events[n:]):
                break
            await asyncio.sleep(0.2)
    finally:
        await speaking
    await ws.wait_done(after=n, timeout=60)
    assert samples
    for status, dt, active, text, _ in samples:
        assert status == 200
        assert dt < SCRIPT_TIMEOUT_S, f"/healthz took {dt:.2f}s during a turn"
        assert isinstance(active, dict) and active, text
        assert '"active":null' not in text
    assert sum(1 for s in samples if s[4]) >= 2, "no /healthz sample landed inside the response"


# ---------------------------------------------------------------------------
# /voices on the deployment registry
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "headers",
    [
        {},
        {"Authorization": "Bearer wrong-token"},
        {"Authorization": f"Bearer {BB_TOKEN}x"},
        {"Authorization": f"Bearer {BB_TOKEN[:-1]}"},
        {"Authorization": "Bearer"},
        {"Authorization": f"Basic {BB_TOKEN}"},
        {"Authorization": BB_TOKEN},
        {"X-Api-Key": BB_TOKEN},
    ],
    ids=["none", "wrong", "suffix", "prefix", "scheme-only", "basic", "no-scheme", "other-header"],
)
def test_voices_rejects_missing_or_wrong_token(gateway, headers):
    """http-voices-auth: /voices without a valid 'Authorization: Bearer <token>'
    is 401 with WWW-Authenticate: Bearer and {"error": "unauthorized"}."""
    r, _ = _get(gateway, "/voices", headers=headers)
    assert r.status_code == 401, r.text[:200]
    assert r.headers.get("www-authenticate", "").lower().startswith("bearer"), dict(r.headers)
    assert r.json() == {"error": "unauthorized"}
    assert "voices" not in r.text


@pytest.mark.parametrize("scheme", ["Bearer", "bearer", "BEARER"])
def test_voices_accepts_bearer_token_any_scheme_case(gateway, scheme):
    """http-voices-auth: the right token is accepted; the auth scheme name is
    case-insensitive (RFC 7235)."""
    r, _ = _get(gateway, "/voices", headers={"Authorization": f"{scheme} {BB_TOKEN}"})
    assert r.status_code == 200, r.text[:200]


def test_voices_payload_shape_without_paths(gateway):
    """http-voices-payload: {default, voices:[{id, name, description, default}]}
    with unique ids, exactly one default:true equal to the top-level default,
    and no reference-file paths, tokens or worker URLs."""
    r, _ = _get(gateway, "/voices", headers=AUTH)
    assert r.status_code == 200
    assert _is_json(r), r.headers.get("content-type")
    body = r.json()
    _check_voices_shape(body)
    text = r.text
    for leak in (".wav", ".txt", "ref_audio", "ref_text", BB_TOKEN, "http://", "/home/", "~/"):
        assert leak not in text, f"/voices exposes {leak!r}: {text}"


def test_voices_cannot_be_added_over_http(gateway):
    """voices-offline-only: there is no HTTP endpoint to add or replace voices;
    write methods on /voices fail and the list is unchanged."""
    before = _voices(gateway)
    new_voice = {"id": "injected_voice_v1", "name": "x", "ref_audio": "/etc/passwd", "ref_text": "x"}
    for method in ("POST", "PUT"):
        r = httpx.request(method, gateway.base_url + "/voices", headers=AUTH, json=new_voice, timeout=10, **PLAIN_HTTP)
        assert 400 <= r.status_code < 500, f"{method} /voices -> {r.status_code}"
    assert _voices(gateway) == before


# ---------------------------------------------------------------------------
# voice registry (each test restarts the gateway with its own registry)
# ---------------------------------------------------------------------------


def test_registry_file_keeps_valid_entries_in_order(start_gateway, tmp_path, ref_voice):
    """voices-registry-format, voices-default-fallback (rule 1): from
    ECHOBRIDGE_TTS_VOICE_REGISTRY the gateway keeps entries whose id matches
    ^[a-z0-9_]{4,80}$, whose ref_audio exists (absolute, relative to the
    registry file, or ~-expanded) and that have inline ref_text or a non-empty
    ref_text_file.  Broken entries are dropped without failing startup,
    a duplicate id keeps the first entry, order is preserved, name defaults to
    the id and description to "", and a usable "default" is honoured."""
    d = tmp_path
    shutil.copy(ref_voice.audio, d / "voice_a.wav")
    (d / "ref.txt").write_text(ref_voice.text, encoding="utf-8")
    (d / "empty.txt").write_text("  \n", encoding="utf-8")
    good = {"ref_audio": "voice_a.wav", "ref_text": ref_voice.text}
    entries: list[Any] = [
        {"id": "first_voice_v1", "name": "第一", "description": "first",
         "ref_audio": str(d / "voice_a.wav"), "ref_text": ref_voice.text},
        {"id": "Bad-Voice_v1", **good},                       # invalid characters
        {"id": "abc", **good},                                # too short
        {"id": "x" * 81, **good},                             # too long
        "not-an-object",
        {"name": "无 id", **good},                             # no id
        {"id": "missing_audio_v1", "ref_audio": "missing.wav", "ref_text": ref_voice.text},
        {"id": "no_text_v1", "ref_audio": "voice_a.wav"},
        {"id": "empty_text_v1", "ref_audio": "voice_a.wav", "ref_text_file": "empty.txt"},
        {"id": "rel_voice_v1", "ref_audio": "voice_a.wav", "ref_text_file": "ref.txt"},
        {"id": "first_voice_v1", "name": "重复", "description": "dup", **good},
    ]
    expected = [
        ("first_voice_v1", "第一", "first", False),
        ("rel_voice_v1", "rel_voice_v1", "", True),
    ]
    tilde = _tilde_path(ref_voice.audio)
    if tilde:
        entries.append({"id": "tilde_voice_v1", "name": "波浪", "description": "tilde",
                        "ref_audio": tilde, "ref_text": ref_voice.text})
        expected.append(("tilde_voice_v1", "波浪", "tilde", False))
    registry = _write_json(d / "registry.json", {"default": "rel_voice_v1", "voices": entries})

    body = _voices_without_models(start_gateway, {"ECHOBRIDGE_TTS_VOICE_REGISTRY": str(registry)})
    assert body["default"] == "rel_voice_v1"
    assert _summary(body) == expected


def test_registry_default_unusable_uses_configured_voice_id(start_gateway, fallback_registry):
    """voices-default-fallback (rule 2): when the registry "default" is not a
    usable voice, ECHOBRIDGE_TTS_VOICE_ID becomes the default if it is listed."""
    overrides = {k: v for k, v in fallback_registry.items() if k.startswith("ECHOBRIDGE_")}
    overrides["ECHOBRIDGE_TTS_VOICE_ID"] = "beta_voice_v1"
    body = _voices_without_models(start_gateway, overrides)
    assert body["default"] == "beta_voice_v1"
    assert [v["id"] for v in body["voices"]] == ["alpha_voice_v1", "beta_voice_v1"]


def test_registry_default_unusable_adds_legacy_voice(start_gateway, fallback_registry):
    """voices-default-fallback (rule 3): when neither the registry "default" nor
    ECHOBRIDGE_TTS_VOICE_ID is listed but the legacy TTS_REF_AUDIO/TTS_REF_TEXT
    pair is usable, the legacy voice TTS_VOICE_ID is offered and is the default;
    the registry voices stay listed in order."""
    overrides = {k: v for k, v in fallback_registry.items() if k.startswith("ECHOBRIDGE_")}
    overrides["ECHOBRIDGE_TTS_VOICE_ID"] = "legacy_voice_v1"
    body = _voices_without_models(start_gateway, overrides)
    assert body["default"] == "legacy_voice_v1"
    ids = [v["id"] for v in body["voices"]]
    assert sorted(ids) == ["alpha_voice_v1", "beta_voice_v1", "legacy_voice_v1"]
    assert ids.index("alpha_voice_v1") < ids.index("beta_voice_v1")


def test_registry_default_unusable_without_legacy_uses_first(start_gateway, fallback_registry):
    """voices-default-fallback (rule 4): with no usable registry default, no
    listed TTS_VOICE_ID and a missing legacy TTS_REF_AUDIO, the first usable
    registry voice is the default."""
    overrides = {k: v for k, v in fallback_registry.items() if k.startswith("ECHOBRIDGE_")}
    overrides["ECHOBRIDGE_TTS_VOICE_ID"] = "legacy_voice_v1"
    overrides["ECHOBRIDGE_TTS_REF_AUDIO"] = fallback_registry["missing_audio"]
    body = _voices_without_models(start_gateway, overrides)
    assert body["default"] == "alpha_voice_v1"
    assert [v["id"] for v in body["voices"]] == ["alpha_voice_v1", "beta_voice_v1"]


def test_no_registry_auto_registers_candidate_voices(start_gateway, tmp_path, ref_voice):
    """voices-registry-missing: with no voices.json in ECHOBRIDGE_TTS_VOICE_DIR
    but candidate_1..3.wav and reference.txt present, the three confirmed voices
    of docs/VOICES.md are offered, mingyue_v1 first and default."""
    d = tmp_path / "voice-dir"
    d.mkdir()
    for i in (1, 2, 3):
        shutil.copy(ref_voice.audio, d / f"candidate_{i}.wav")
    (d / "reference.txt").write_text(ref_voice.text, encoding="utf-8")
    body = _voices_without_models(start_gateway, {
        "ECHOBRIDGE_TTS_VOICE_REGISTRY": "",
        "ECHOBRIDGE_TTS_VOICE_DIR": str(d),
        "ECHOBRIDGE_TTS_VOICE_ID": "mingyue_v1",
    })
    assert body["default"] == "mingyue_v1"
    assert _summary(body) == [
        ("mingyue_v1", "月月", "温暖自然，默认声线", True),
        ("mingyue_xixi_v1", "汐汐", "明亮活泼，音调偏高", False),
        ("mingyue_nuonuo_v1", "糯糯", "软糯温柔，音量偏轻", False),
    ]


def test_bad_registry_falls_back_to_single_configured_voice(start_gateway, tmp_path, ref_voice):
    """voices-registry-missing: an unreadable voices.json (and no candidate
    files) does not stop the gateway; /voices offers the single legacy voice
    ECHOBRIDGE_TTS_VOICE_ID as the default."""
    d = tmp_path / "voice-dir"
    d.mkdir()
    (d / "voices.json").write_text("{ this is not json", encoding="utf-8")
    shutil.copy(ref_voice.audio, d / "legacy.wav")
    (d / "legacy.txt").write_text(ref_voice.text, encoding="utf-8")
    body = _voices_without_models(start_gateway, {
        "ECHOBRIDGE_TTS_VOICE_REGISTRY": "",
        "ECHOBRIDGE_TTS_VOICE_DIR": str(d),
        "ECHOBRIDGE_TTS_VOICE_ID": "abc_voice_v1",
        "ECHOBRIDGE_TTS_REF_AUDIO": str(d / "legacy.wav"),
        "ECHOBRIDGE_TTS_REF_TEXT": str(d / "legacy.txt"),
    })
    assert body["default"] == "abc_voice_v1"
    assert [(v["id"], v["default"]) for v in body["voices"]] == [("abc_voice_v1", True)]

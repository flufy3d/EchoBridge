"""Fixtures for the protocol-level black-box suite.

Run with ``scripts/test_blackbox.sh``.  The suite starts the gateway under test
itself (``ECHOBRIDGE_BB_CMD``, default: the Python gateway) against a fake
OpenAI-compatible LLM, with the deployment env file for everything else
(models, VAD, voices).

Only one gateway process runs at a time: the C++ engine holds the models in
its own process, so two instances would not fit on the GPU.  A test that needs
other env settings asks ``start_gateway(overrides)``; the pool stops the
running gateway and starts one with those settings, and the next test that
uses ``gateway`` gets the default one back.  Tests run strictly one after
another: the gateway serves one session at a time.

Starting a gateway takes about 9 s, so the tests on the default one run first
and those that ask for the same other settings run next to each other.
Utterances go out faster than real time, except where timing is the subject
(``REALTIME_MODULES`` and tests marked ``realtime``).
"""

from __future__ import annotations

import time

import httpx
import pytest
import pytest_asyncio

from .harness import EmptyASR, FailingTTS, FakeLLM, Gateway, Reply, Ws


FAST_SPEECH = 8.0
REALTIME_MODULES = {"test_lookup", "test_smoke"}


def pytest_configure(config):
    config.addinivalue_line("markers", "realtime: send speech at its real speed")
    config.addinivalue_line("markers", "slow: long, or needs a gateway of its own; left out by test_blackbox.sh --quick")


def pytest_collection_modifyitems(items):
    def group(item) -> int:
        names = item.fixturenames
        if "start_gateway" not in names:
            return 0
        if "preempt_gw" in names:  # those that then switch to another gateway go last
            return 2 if "start_gateway" in item.function.__code__.co_varnames else 1
        return 3 if "failing_tts" in names else 4

    items.sort(key=group)  # stable: file order within a group
    for item in items:
        if group(item) in (2, 4):
            item.add_marker("slow")


@pytest.fixture(autouse=True)
def _speech_speed(request, monkeypatch):
    realtime = (request.module.__name__.rpartition(".")[2] in REALTIME_MODULES
                or request.node.get_closest_marker("realtime"))
    monkeypatch.setattr(Ws, "speed", 1.0 if realtime else FAST_SPEECH)


class GatewayPool:
    def __init__(self, fake_llm: FakeLLM):
        self.fake_llm = fake_llm
        self.current: Gateway | None = None
        self.key: tuple | None = None

    def get(
        self,
        overrides: dict[str, str] | None = None,
        timeout: float | None = None,
        wait: str = "readyz",
    ) -> Gateway:
        """A running gateway with ``overrides``.

        ``wait="healthz"`` returns once the gateway serves HTTP even if
        /readyz never turns 200 (e.g. a model that is down on purpose).
        """
        key = tuple(sorted((overrides or {}).items()))
        if self.current and self.key == key and self.current.proc and self.current.proc.poll() is None:
            if wait == "readyz" and self.current.ready_by != "readyz":
                self.current.wait_ready("readyz", timeout or 600.0)
            return self.current
        self.close()
        self.current = Gateway(self.fake_llm, dict(key)).start(timeout, wait=wait)
        self.key = key
        return self.current

    def close(self) -> None:
        if self.current:
            self.current.stop()
        self.current = None
        self.key = None


@pytest.fixture(scope="session")
def fake_llm():
    llm = FakeLLM().start()
    yield llm
    llm.stop()


@pytest.fixture(scope="session")
def gateway_pool(fake_llm):
    pool = GatewayPool(fake_llm)
    yield pool
    pool.close()


@pytest.fixture
def gateway(gateway_pool):
    """The gateway with the default contract configuration."""
    return gateway_pool.get()


@pytest.fixture
def start_gateway(gateway_pool):
    """``start_gateway({"ECHOBRIDGE_X": "1"})`` -> a gateway with those env
    overrides; ``start_gateway(overrides, wait="healthz")`` does not wait for
    /readyz."""
    return gateway_pool.get


@pytest.fixture(scope="session")
def failing_tts():
    """A TTS worker stub that reports healthy and fails every synthesis.

    Point ``ECHOBRIDGE_TTS_URL`` at ``failing_tts.url``.  A target that does
    not route TTS through that URL cannot be faulted this way: check the
    outcome and skip.
    """
    tts = FailingTTS()
    yield tts
    tts.stop()


@pytest.fixture(scope="session")
def empty_asr():
    """An ASR worker stub that reports healthy and returns an empty
    transcript for every request.

    Point ``ECHOBRIDGE_ASR_URL`` at ``empty_asr.url``.  A target that does
    not route ASR through that URL cannot be faulted this way: read
    ``empty_asr.transcribe_requests`` before the utterance, check that it
    grew, and skip otherwise.
    """
    asr = EmptyASR()
    yield asr
    asr.stop()


@pytest.fixture(autouse=True)
def _slot_idle(gateway_pool):
    """Start every test with a free session slot: the previous test's socket
    may still be closing on the gateway side.  Does not start a gateway."""
    gw = gateway_pool.current
    if gw is not None and gw.proc is not None and gw.proc.poll() is None:
        deadline = time.monotonic() + 20
        while time.monotonic() < deadline:
            try:
                if gw.get("/healthz", timeout=3).json().get("active") is None:
                    break
            except (httpx.HTTPError, ValueError):
                break
            time.sleep(0.1)
    yield


@pytest.fixture(autouse=True)
def _reset_llm(fake_llm, _slot_idle):
    fake_llm.reset(Reply())
    yield


@pytest_asyncio.fixture
async def ws(gateway):
    client = await Ws.connect(gateway)
    yield client
    await client.close()


@pytest_asyncio.fixture
async def session(ws):
    """A connected client after session.create -> session.created/updated."""
    await ws.session_create()
    return ws

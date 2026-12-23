"""Fixtures for the protocol-level black-box suite.

Run with ``scripts/test_blackbox.sh``.  The suite starts the gateway under test
itself (``ECHOBRIDGE_BB_CMD``, default: the Python gateway) against a fake
OpenAI-compatible LLM, with the deployment env file for everything else
(models, VAD, voices).

Each pytest process runs one gateway at a time, and one test at a time: the
gateway serves one session.  A test that needs other env settings asks
``start_gateway(overrides)``; the pool stops the running gateway and starts one
with those settings, and the next test that uses ``gateway`` gets the default
one back.

test_blackbox.sh runs two such processes (pytest-xdist, ``--dist loadgroup``).
Two gateways fit on an 8 GB card only with MemKernel's models on the CPU
(``ECHOBRIDGE_MEMKERNEL_GPU=0``) and without a second preempt model, so the tests
that need the preempt model or the memory on the GPU share one group: a group
never runs on two workers at once.  The engine reports ``vram_mb`` as the change
in the whole card's use, and on Windows another gateway's memory can show up in
it at any moment, so the test that checks it comes first and the second worker
waits until its gateway is up.

Starting a gateway takes about 9 s, so the tests on the default one run first
and those that ask for the same other settings run next to each other.
Utterances go out faster than real time, except where timing is the subject
(``REALTIME_MODULES`` and tests marked ``realtime``).
"""

from __future__ import annotations

import os
import tempfile
import time
from pathlib import Path

import httpx
import pytest
import pytest_asyncio

from .harness import EmptyASR, FailingTTS, FakeLLM, Gateway, Reply, Ws


FAST_SPEECH = 8.0
REALTIME_MODULES = {"test_lookup", "test_smoke"}


def pytest_configure(config):
    config.addinivalue_line("markers", "realtime: send speech at its real speed")
    config.addinivalue_line("markers", "xdist_group(name): run on one worker, next to the others of that name")
    config.addinivalue_line("markers", "slow: long, or needs a gateway of its own; left out by test_blackbox.sh --quick")


@pytest.fixture(scope="session", autouse=True)
def _share_gpu(request):
    if hasattr(request.config, "workerinput"):  # a pytest-xdist worker
        with pytest.MonkeyPatch.context() as mp:
            mp.setenv("ECHOBRIDGE_BB_MEMKERNEL_GPU", "0")
            yield
    else:
        yield


VRAM_TEST = "test_readyz_reports_preempt"
_first_gateway_up: Path | None = None  # set in a parallel run that includes VRAM_TEST


def pytest_collection_modifyitems(config, items):
    def group(item) -> int:
        names = item.fixturenames
        if "start_gateway" not in names:
            return 0
        if "preempt_gw" in names:  # those that then switch to another gateway go last
            return 2 if "start_gateway" in item.function.__code__.co_varnames else 1
        return 3 if "failing_tts" in names else 4

    def shared(item) -> str:  # tests marked to share a gateway run next to each other
        mark = item.get_closest_marker("xdist_group")
        return mark.args[0] if mark else ""

    def last(item) -> bool:  # ... and those that then switch to another gateway go last
        mark = item.get_closest_marker("xdist_group")
        return bool(mark and mark.kwargs.get("last"))

    # Stable: file order within a group.
    items.sort(key=lambda item: (group(item), shared(item), last(item)))
    for item in items:
        if group(item) in (2, 4):
            item.add_marker("slow")

    if not hasattr(config, "workerinput"):
        return
    # Parallel run: tests on the default gateway go to whichever worker is free; those with other settings stay
    # together, so that a worker does not restart its gateway more often than a serial run.
    def xdist_group(item) -> str | None:
        module = item.module.__name__.rpartition(".")[2]
        if shared(item):
            return shared(item)
        if group(item) == 0:
            return None
        if module in ("test_preempt", "test_memory"):
            return "big_gpu"  # see the module docstring
        return "tts_fail" if group(item) == 3 else module

    for item in items:
        name = xdist_group(item)
        if name and not shared(item):
            item.add_marker(pytest.mark.xdist_group(name))
    # The longest group first, the single tests last: they even out the end of the run.
    order = {"big_gpu": 0, None: 2}
    # test_memory after test_preempt, whose tests on one gateway then stay together.
    items.sort(key=lambda item: (item.name != VRAM_TEST, order.get(xdist_group(item), 1),
                                 "test_memory" in item.module.__name__))
    if items and items[0].name == VRAM_TEST:
        global _first_gateway_up
        _first_gateway_up = Path(tempfile.gettempdir()) / f"echobridge-bb-{config.workerinput['testrunuid']}.up"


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
        self.started = False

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
        first_up = _first_gateway_up if not self.started else None
        first_worker = os.environ.get("PYTEST_XDIST_WORKER") == "gw0"  # it gets the first group
        if first_up and not first_worker:
            deadline = time.monotonic() + 120
            while not first_up.exists() and time.monotonic() < deadline:
                time.sleep(0.1)
            first_up.unlink(missing_ok=True)
        self.started = True
        try:
            self.current = Gateway(self.fake_llm, dict(key)).start(timeout, wait=wait)
        finally:
            if first_up and first_worker:
                first_up.touch()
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

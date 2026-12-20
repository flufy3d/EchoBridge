"""Generate var/gateway_selftest/cases.json: the C++ gateway text module's selftest cases.

Phase 3 plan §6.1, interfaces §6.1/§7.  Every expected value comes from running the Python the C++
module (engine/src/text.{h,cpp}) replaces, imported from ``src/echobridge`` (Python gateway at 656de90):

- ``clean_for_tts``, ``has_speakable``, ``pop_tts_chunk``, ``split_for_tts``, ``is_stop_command``:
  text.py (``has_speakable`` is ``_has_speakable_text``)
- ``tts_chunker``: the delta loop of session.py ``_stream_speech`` (1250-1273) with the clean of
  ``_synthesize_into`` (1518-1520), re-stated below around the real text.py functions (the session
  method itself needs a pacer, a TTS and a socket)
- ``is_hotword_echo``, ``parse_hotwords``: asr.py
- ``asr_override``: session.py ``Session._apply_asr_extension``, called on a stand-in ``self``
- ``full_duplex``: session.py ``_as_bool`` and ``Session._apply_audio_extension`` (stand-in ``self``)
- ``py_str``: ``str()``; ``build_system_prompt``: prompts.py (sha256 of the prompt + the fingerprint)
- ``convert_tools``: tools.py ``convert_tools`` + ``available_tool_names``; ``json_arguments``: tools.py
- ``extract_tool_results``, ``extract_fields``: protocol.py
- ``b64_decode``: ``base64.b64decode`` under session.py:554-557's ``except Exception``;
  ``b64_encode``: ``base64.b64encode``; ``code_points``: ``bytes.decode("utf-8", "replace")``

Deliberate differences from Python, each confined to marked cases:

- ``asr_override``: the hotwords form's context is cut to 400 code points like the context form
  (CHG, plan §4.5.1); the expected value applies that cut to Python's ``build_asr_context``.
- ``pop_tts_chunk_streaming`` and ``tts_chunker`` carry the plan's FIX #4 (§4.9.2, PHASE9.md:245):
  a complete URL token leaves the buffer before the cut search, and a token (or a scheme still being
  typed: ``https:``, ``http:/``, ``httpſ``) at the buffer end stays in ``rest``.  A token is the
  scheme of text.py:8 followed by ASCII up to whitespace (``_TOKEN_RE``): unlike text.py's ``\\S+`` it
  ends at the first non-ASCII code point, so Chinese glued after a URL is spoken (review TEXT-R1).
  Cases with ``source: python`` have no ``https?:``/``www.``/``httpſ`` anywhere and must equal Python
  exactly.  ``source: hand`` cases carry hand-written expectations; ``source: model`` cases come from
  ``fix4_pop`` below (the same rule restated on top of the real text.py functions, so they show
  that the C++ and this restatement agree, not that the rule is right); both keep Python's own output
  in ``py`` for the report.  The generator asserts that the model reproduces every hand-written
  expectation.
- ``tts_chunker_url_props`` (review TEXT-R3) checks properties of what a URL stream speaks, with no
  chunker model: the spoken text, without whitespace and STRONG/CLAUSE punctuation, equals the full
  text with its URL tokens removed and then ``clean_for_tts`` applied; every CJK ideograph of the
  full text is spoken, in order (this one needs no URL rule at all); and no chunk holds ``//``,
  ``://``, ``http`` or ``www`` unless the expected spoken text does.

Run from the repo root, CPU only::

    PYTHONPATH=src ~/.venvs/echobridge/bin/python scripts/gateway_text_cases.py
    echobridge-gateway-tool --selftest var/gateway_selftest/cases.json
"""

from __future__ import annotations

import argparse
import ast
import base64
import hashlib
import json
import random
import re
import sys
import types
import unicodedata
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from echobridge import asr as A  # noqa: E402
from echobridge import prompts as PR  # noqa: E402
from echobridge import protocol as P  # noqa: E402
from echobridge import text as T  # noqa: E402
from echobridge import tools as TL  # noqa: E402
from echobridge.session import Session, _as_bool  # noqa: E402

# ---------------------------------------------------------------------------------------------------
# corpus pieces
# ---------------------------------------------------------------------------------------------------

CJK = "你好我们今天天气很不错一起去公园散步然后回家路上看到花小鲸鱼超级可爱月亮星星朋友说话问题时间北京上海明天早上八点出发记得带雨伞水故事老和尚庙山"
FUNC = "的了吗呢吧呀啊和与在是有就都而但着过地得"
STRONG = "。！？!?；;\n"
CLAUSE = "，,、：:～~…"
OTHER_PUNCT = "「」『』（）()《》“”‘’\"'-—·.．/\\@&%+=<>|"
SPACES = [" ", "  ", "\t", "\u3000", "\u00a0", "\u2028", "\u0085", "\u001c", "\r\n", "\u200b", "\u180e", "\ufeff", "\u2009", "\x0b"]
ASCII_WORDS = ["OpenAI", "ChatGPT", "really", "likes", "and", "models", "Claude", "API", "x", "hello", "world",
               "it's", "e-mail", "snake_case", "R2-D2", "a", "I", "TTS", "ok", "Wait", "STOP", "x" * 30]
NUMBERS = ["3.14", "1,000", "3:14", "3～5", "3~5", "12．5", "2026", "1,000,000", "0.5", "10:30", "１２３", "²", "①",
           "٣", "3.", ".5", "1,", ",5", "3:", "１,０００", "3：14", "3．", "٣.٤", "²,³", "4:", ":5"]
COMBINING = ["e\u0301", "a\u0308", "\u20dd", "\u0300", "n\u0303", "か\u3099", "\u0345", "\u0301\u0301", "x\u0327", "3\u0301"]
EMOJI = ["😀", "👍", "❤️", "👨‍👩‍👧", "👍🏽", "🇨🇳", "✨", "☀️", "©", "®", "™", "°", "^", "`", "¨", "´", "˜", "€", "$", "%",
         "\ufe0f", "\u200d", "🏽", "①", "〒", "♪"]
MARKDOWN = ["**", "*", "_", "#", "## ", "> ", "[", "]", "`", "```", "- ", "1. ", "[链接](x)", "__", "~~"]
URLS = ["https://example.com/a", "http://x.y/z?q=1", "www.foo.com", "HTTPS://A.B", "httpſ://x.cn", "http://", "https://",
        "ftp://x", "Www.Bar.org/x", "http:/", "www.", "https:", "hTtP://中文.cn/路径", "http:///", "wwww.x"]
# what FIX #4 can act on: a scheme start, or "httpſ" (U+017F is an IGNORECASE 's'), which the guard holds
URLISH = re.compile(r"(?i:https?:|www\.)|(?i:http)\u017f")


def piece(rng: random.Random, allow_url: bool = True) -> str:
    r = rng.random()
    if r < 0.40:
        return "".join(rng.choice(CJK + FUNC) for _ in range(rng.randint(1, 6)))
    if r < 0.52:
        return rng.choice(STRONG + CLAUSE)
    if r < 0.57:
        return rng.choice(OTHER_PUNCT)
    if r < 0.64:
        return rng.choice(SPACES)
    if r < 0.74:
        return rng.choice(ASCII_WORDS)
    if r < 0.82:
        return rng.choice(NUMBERS)
    if r < 0.86:
        return rng.choice(COMBINING)
    if r < 0.92:
        return rng.choice(EMOJI)
    if r < 0.97:
        return rng.choice(MARKDOWN)
    return rng.choice(URLS) if allow_url else rng.choice(CJK)


def rand_text(rng: random.Random, lo: int = 1, hi: int = 14, allow_url: bool = True) -> str:
    return "".join(piece(rng, allow_url) for _ in range(rng.randint(lo, hi)))


def test_texts() -> list[str]:
    """String literals with CJK from the Python and black-box tests: the replies the FakeLLM streams."""
    out: set[str] = set()
    for f in sorted((REPO / "tests").rglob("*.py")):
        try:
            tree = ast.parse(f.read_text(encoding="utf-8"))
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                v = node.value
                if re.search(r"[\u4e00-\u9fff]", v) and len(v) <= 400:
                    out.add(v)
    out.update([
        "这是一个很长很长的回答，" * 8,
        "你来啦，我在呢。",
        "我们一起去公园散步然后回家的路上看到了很多花和很多可爱的小动物还有蓝色的天空",
        "一二三四五六七八九十十一十二十三十四十五",
        "你好呀，我今天看到了一只超级可爱的小鲸鱼，它 really likes 3.14 and OpenAI models，真的很可爱。",
        "**重点**：看 https://example.com/a 😀，好的！",
        "**😀👍**",
        "好的，我们明天早上八点出发，记得带上雨伞和水。",
        "从前有一座山，山里有一座庙，庙里有个老和尚在给小和尚讲故事。故事讲的是什么呢？我们慢慢听。",
    ])
    return sorted(out)


def mutate(rng: random.Random, s: str, allow_url: bool = True) -> str:
    chars = list(s)
    for _ in range(rng.randint(1, 4)):
        pos = rng.randint(0, len(chars))
        chars[pos:pos] = list(piece(rng, allow_url))
    return "".join(chars)


def long_text(rng: random.Random, replies: list[str], allow_url: bool = True) -> str:
    r = rng.random()
    if r < 0.3:
        return "".join(rng.choice(CJK + FUNC) for _ in range(rng.randint(30, 90)))
    if r < 0.45:
        words = [rng.choice(ASCII_WORDS + NUMBERS) for _ in range(rng.randint(8, 30))]
        return rng.choice([" ", ""]).join(words)
    if r < 0.6:
        return "".join(rand_text(rng, 4, 10, allow_url) for _ in range(rng.randint(2, 5)))
    return "".join(rng.choice(replies) for _ in range(rng.randint(2, 5)))


def splits(rng: random.Random, s: str) -> list[list[str]]:
    """Delta sequences for one reply: whole, 1/2/3 code points (2 = the FakeLLM default), random sizes,
    and random sizes with empty deltas mixed in."""
    out = [[s]]
    for k in (1, 2, 3):
        out.append([s[i : i + k] for i in range(0, len(s), k)])
    for _ in range(2):
        parts, i = [], 0
        while i < len(s):
            n = rng.randint(1, 8)
            parts.append(s[i : i + n])
            i += n
        out.append(parts)
    parts, i = [], 0
    while i < len(s):
        if rng.random() < 0.2:
            parts.append("")
        n = rng.randint(1, 5)
        parts.append(s[i : i + n])
        i += n
    out.append(parts)
    return out


# ---------------------------------------------------------------------------------------------------
# the streaming loop (session.py:1250-1273, 1518-1520) and FIX #4
# ---------------------------------------------------------------------------------------------------

# FIX #4's URL token: text.py:8's scheme, then ASCII up to whitespace, possibly none (review TEXT-R1).
# Only the scheme is case-insensitive: the class must not be, or sre would fold U+017F into it.
_TOKEN_RE = re.compile(r"(?i:https?://|www\.)[^\s\x80-\U0010ffff]*")
# a scheme still being typed at the buffer end that text.py could cut inside or right after: a proper
# prefix of https:// / http:// / www. that is not all ASCII word characters (review TEXT-R2: httpſ)
_GUARD_RE = re.compile(r"(?:(?i:https?:/?)|(?i:http)\u017f)\Z")


def strip_tokens(s: str) -> str:
    """Every URL token removed, repeated until none is left (a removal can join "http" + "ſ://")."""
    while True:
        t = _TOKEN_RE.sub("", s)
        if t == s:
            return t
        s = t


def strip_stream(buffer: str) -> tuple[str, str]:
    """(head, tail): complete tokens removed (repeated as above); tail = the token reaching the end."""
    s = buffer
    while True:
        parts, pos, tail, removed = [], 0, "", False
        for m in _TOKEN_RE.finditer(s):
            parts.append(s[pos : m.start()])
            if m.end() == len(s):
                tail = m.group(0)
            else:
                removed = True
            pos = m.end()
        if not tail:
            parts.append(s[pos:])
        head = "".join(parts)
        if not removed:
            return head, tail
        s = head + tail


def fix4_pop(buffer: str, first: bool, **kw) -> tuple[str, str]:
    """FIX #4 (plan §4.9.2) restated on top of the real text.py: complete URL tokens leave the buffer;
    a token reaching the end, or a scheme still being typed there (_GUARD_RE), stays in ``rest`` and
    the cut is searched only before it."""
    head, tail = strip_stream(buffer)
    if not tail:
        g = _GUARD_RE.search(head)
        if g:
            head, tail = head[: g.start()], head[g.start() :]
    chunk, rest = T.pop_tts_chunk(head, first_chunk=first, **kw)
    return chunk, rest + tail


def stream(deltas: list[str], pop=None, pops: list | None = None, fix4: bool = False) -> dict:
    """session.py:1250-1273 around the real text.py; ``fix4`` uses fix4_pop and drops the URL tokens
    of the final buffer before split_for_tts, as the C++ TtsChunker::flush does."""
    if fix4:
        pop = fix4_pop
    pop = pop or (lambda b, f: T.pop_tts_chunk(b, first_chunk=f))
    buffer, first, pushes = "", True, []
    for delta in deltas:
        out: list[str] = []
        if isinstance(delta, str) and delta:
            buffer += delta
            while True:
                if pops is not None:
                    pops.append((buffer, first))
                chunk, buffer = pop(buffer, first)
                if not chunk:
                    break
                cleaned = T.clean_for_tts(chunk)
                if cleaned:
                    out.append(cleaned)
                first = False
        pushes.append(out)
    flush: list[str] = []
    if fix4:
        buffer, _ = strip_stream(buffer)  # the stream has ended: the open token goes too
    if buffer.strip():
        for chunk in T.split_for_tts(buffer):
            cleaned = T.clean_for_tts(chunk)
            if cleaned:
                flush.append(cleaned)
    return {"push": pushes, "flush": flush}


# Hand-written FIX #4 expectations: (buffer, first_chunk, chunk, rest).  Derived by hand from the rule
# in §4.9.2 and text.py's cut rules; Python's own pop_tts_chunk output is stored next to each case.
HAND_POP = [
    ("看 https://example.com/a 好的。", True, "", "看  好的。"),
    ("看 https://example.com/a 好的。", False, "看  好的。", ""),
    ("我们访问https:", True, "", "我们访问https:"),
    ("我们访问https://exa", True, "", "我们访问https://exa"),
    ("你好呀，请看https://example.com/a", True, "", "你好呀，请看https://example.com/a"),
    ("今天天气很好，我们去公园玩吧。详情见https://a.cn/x", True, "今天天气很好，", "我们去公园玩吧。详情见https://a.cn/x"),
    ("我们去公园玩吧。详情见https://a.cn/x", False, "我们去公园玩吧。", "详情见https://a.cn/x"),
    ("详情见https://a.cn/x", False, "", "详情见https://a.cn/x"),
    ("我们一起去公园散步然后回家的路上看到了很多花 https://x.cn/p 和很多可爱的小动物还有蓝色的天空", False,
     "我们一起去公园散步然后回家的路上看到了很多花  和很多可爱的小动物还有", "蓝色的天空"),
    ("请访问www.example.com获取更多信息，谢谢", True, "请访问获取更多信息，", "谢谢"),
    ("看HTTPS://EXAMPLE.COM 好", True, "", "看 好"),
    ("看httpſ://x.cn 好的呀，我们走吧", True, "看 好的呀，", "我们走吧"),
    ("好的，我把链接发你：http:/", True, "好的，我把链接发你：", "http:/"),
    ("官网是www.", True, "", "官网是www."),
    ("链接 https://a.b/c 已经发给你了，请查收。", True, "链接  已经发给你了，", "请查收。"),
    ("看 http://a.cn 和 https://b.cn/x", True, "", "看  和 https://b.cn/x"),
    ("看 https://a.cn/x ", True, "", "看  "),
    ("https://a.cn/x 这是链接。好的，我们继续聊吧", True, "这是链接。", "好的，我们继续聊吧"),
    ("地址是http://", True, "", "地址是http://"),
    ("我喜欢https协议，因为安全", True, "我喜欢https协议，", "因为安全"),
    ("好 http://a.b c", True, "", "好  c"),
    ("HTTP:", True, "", "HTTP:"),
    ("说完了。https://a.cn", False, "说完了。", "https://a.cn"),
    ("网址：www.a", True, "", "网址：www.a"),
    # review TEXT-R1: text glued after a URL (no whitespace) is kept; the token ends at the first
    # non-ASCII code point
    ("详情请访问https://a.cn，我们明天见。好的，再见！今天就聊到这里吧，祝你周末愉快。", True, "详情请访问，",
     "我们明天见。好的，再见！今天就聊到这里吧，祝你周末愉快。"),
    ("你可以看看www.example.com。另外，记得多喝水，早点休息，明天我们再继续聊。", True, "你可以看看。",
     "另外，记得多喝水，早点休息，明天我们再继续聊。"),
    ("https://a.cn/x是官网，上面有很多资料可以参考，你有空可以去看看，我们下次再聊。", True, "是官网，上面有很多资料可以参考，",
     "你有空可以去看看，我们下次再聊。"),
    ("好的呀呀，详情请访问https://a.cn/pa", True, "好的呀呀，", "详情请访问https://a.cn/pa"),
    ("详见[官网](https://a.cn)，欢迎访问。", True, "详见[官网](，", "欢迎访问。"),
    ("百科链接https://zh.wikipedia.org/wiki/北京，你可以看看。", True, "百科链接北京，", "你可以看看。"),
    ("官网是https://，稍后发你。", True, "官网是，稍后发你。", ""),
    ("看https://a.cn和www.b.cn两个网站，都不错。", True, "看和两个网站，", "都不错。"),
    ("请访问https://a.cn/x.好吗？我等你。", True, "请访问好吗？", "我等你。"),
    ("www.example.com上有答案，你可以去看看。", True, "上有答案，", "你可以去看看。"),
    ("See https://a.cn/x, then reply.", True, "", "See  then reply."),
    ("好的，网址是http:/x", True, "好的，网址是http:", "/x"),
    # review TEXT-R2: "httpſ" at the end (U+017F is an IGNORECASE 's') is held like "https:"; text.py
    # cuts after the 'ſ' (first case, 15 effective) or between 'p' and 'ſ' (second, cap 15)
    ("小鲸鱼超级可爱月亮星httpſ", True, "", "小鲸鱼超级可爱月亮星httpſ"),
    ("小鲸鱼超级可爱月亮星光httpſ", True, "", "小鲸鱼超级可爱月亮星光httpſ"),
    ("看看小鲸鱼httpſ:/", True, "", "看看小鲸鱼httpſ:/"),
    # removing "www.a" joins "http" and "ſ://b.cn" into a URL, which goes too
    ("看看httpwww.aſ://b.cn 好的", True, "", "看看 好的"),
]

# Hand-written FIX #4 chunker expectations: (deltas, {"push": [...], "flush": [...]}).
_R1 = "**重点**：看 https://example.com/a 😀，好的！"  # test_response.py:411 (2-code-point deltas, harness.py:84)
_R1_D = [_R1[i : i + 2] for i in range(0, len(_R1), 2)]
_R2 = "看 https://example.com/a 好的。"  # PHASE9.md:245, bug #4
_R3 = "请访问www.example.com获取更多信息，谢谢。"
_R3_D = [_R3[i : i + 3] for i in range(0, len(_R3), 3)]
def _d2(s: str) -> list[str]:
    return [s[i : i + 2] for i in range(0, len(s), 2)]


# review TEXT-R2's counterexample: 15 effective code points when the 'ſ' arrives (1-code-point deltas)
_S5 = ["𒞂", "7", "ᴚ", "៥", "\"", "y", "𐴰", "好", "႗", "B", "h", "t", "t", "p", "ſ", ":", "/", "/", "x", ".", "c", "n",
       "\n", "好的。"]
HAND_STREAM = [
    (_R1_D, {"push": [[]] * 3 + [["重点："]] + [[]] * 13 + [["看 ，好的！"]], "flush": []}),
    ([_R2], {"push": [[]], "flush": ["看 好的。"]}),
    (list(_R2), {"push": [[]] * len(_R2), "flush": ["看 好的。"]}),
    (_R3_D, {"push": [[]] * 8 + [["请访问获取更多信息，"], ["谢谢。"]], "flush": []}),
    # review TEXT-R1's three replies, 2-code-point deltas (the FakeLLM's, harness.py:84)
    (_d2("详情请访问https://a.cn，我们明天见。好的，再见！今天就聊到这里吧，祝你周末愉快。"),
     {"push": [[]] * 8 + [["详情请访问，"], [], [], ["我们明天见。"], [], [], ["好的，再见！"]] + [[]] * 7
      + [["今天就聊到这里吧，祝你周末愉快。"]], "flush": []}),
    (_d2("你可以看看www.example.com。另外，记得多喝水，早点休息，明天我们再继续聊。"),
     {"push": [[]] * 10 + [["你可以看看。"]] + [[]] * 10 + [["另外，记得多喝水，早点休息，明天我们再继续聊。"]], "flush": []}),
    (_d2("https://a.cn/x是官网，上面有很多资料可以参考，你有空可以去看看，我们下次再聊。"),
     {"push": [[]] * 14 + [["是官网，上面有很多资料可以参考，"]] + [[]] * 7 + [["你有空可以去看看，我们下次再聊。"]], "flush": []}),
    # review TEXT-R2: "httpſ" reaching 15 effective code points is held until the URL completes
    (list("小鲸鱼超级可爱月亮星httpſ://x.cn\n好的。"), {"push": [[]] * 22 + [["小鲸鱼超级可爱月亮星"], [], [], ["好的。"]], "flush": []}),
    (_S5, {"push": [[]] * 22 + [["𒞂7ᴚ៥\"y𐴰好႗B"], ["好的。"]], "flush": []}),
    (_d2("详见[官网](https://a.cn)，欢迎访问。"), {"push": [[]] * 10 + [["详见官网(，"], [], ["欢迎访问。"]], "flush": []}),
    # a URL first and a URL last; the one still open at the end goes in flush()
    (["https://a.cn 你好，我们去公园吧。详见www.b.cn"], {"push": [["你好，我们去公园吧。"]], "flush": ["详见"]}),
    # a bare scheme at the end: Python's flush reads out "https:" and "//"
    (["我把链接发你：https://"], {"push": [["我把链接发你："]], "flush": []}),
]


# ---------------------------------------------------------------------------------------------------
# groups
# ---------------------------------------------------------------------------------------------------


class Groups:
    def __init__(self) -> None:
        self.g: dict[str, list[dict]] = {}

    def add(self, group: str, case: dict) -> None:
        cases = self.g.setdefault(group, [])
        case = {"id": f"{group}-{len(cases)}", **case}
        cases.append(case)


def jround(v):
    """What the C++ side sees: the value after a JSON round trip (tuples become lists etc.)."""
    return json.loads(json.dumps(v, ensure_ascii=False))


def gen_chunker(G: Groups, rng: random.Random, replies: list[str]) -> list[list[str]]:
    """The chunker groups; returns every URL-ish delta sequence, for tts_chunker_url_props."""
    # texts for the streaming chunker; every pop the loop makes becomes a pop_tts_chunk case
    texts: list[str] = list(replies)
    texts += [mutate(rng, rng.choice(replies)) for _ in range(900)]
    texts += [rand_text(rng, 1, 20) for _ in range(900)]
    texts += [long_text(rng, replies) for _ in range(700)]
    # a first chunk that cleans to nothing (15+ emoji/markdown streamed before any punctuation) still
    # ends the first-chunk rules (session.py:1269 sets first_chunk = False after any popped chunk)
    texts += ["😀" * n + "你好呀，今天天气很好，我们一起去公园散步吧。" for n in range(13, 27)]
    texts += ["*" * n + "好的，我们明天早上八点出发，记得带上雨伞和水。" for n in (15, 16, 22, 30)]
    texts += ["👍🏽" * 9 + "小猫在窗台上晒太阳" + "✨" * 16 + "看起来特别舒服，真的很可爱" * 2, "^_^" * 8 + "你好，朋友", "😀" * 40]
    pop_states: dict[tuple[str, bool], None] = {}
    url_streams: list[list[str]] = []
    n_seq = 0
    for s in texts:
        for deltas in splits(rng, s):
            pops: list = []
            want = stream(deltas, pops=pops)
            for st in pops:
                pop_states.setdefault(st, None)
            if URLISH.search(s):
                url_streams.append(deltas)
                model = stream(deltas, fix4=True)
                if n_seq % 3 == 0:
                    G.add("tts_chunker", {"source": "model", "deltas": deltas, "want": model, "py": want})
            else:
                assert stream(deltas, fix4=True) == want  # FIX #4 is a no-op without URLs
                if n_seq % 2 == 0:
                    G.add("tts_chunker", {"source": "python", "deltas": deltas, "want": want})
            n_seq += 1
    for deltas, want in HAND_STREAM:
        model = stream(deltas, fix4=True)
        assert model == want, (deltas, model, want)
        G.add("tts_chunker", {"source": "hand", "deltas": deltas, "want": want, "py": stream(deltas)})

    # pop_tts_chunk: the loop's buffer states, random strings, both flags, and the split_for_tts params
    states = list(pop_states)
    rng.shuffle(states)
    for buf, first in states[:9000]:
        G.add("pop_tts_chunk", {"in": buf, "first": first, "want": list(T.pop_tts_chunk(buf, first_chunk=first))})
    for _ in range(2500):
        s = rand_text(rng, 1, 25) if rng.random() < 0.7 else long_text(rng, replies)
        for first in (True, False):
            G.add("pop_tts_chunk", {"in": s, "first": first, "want": list(T.pop_tts_chunk(s, first_chunk=first))})
    for _ in range(800):
        s = long_text(rng, replies) if rng.random() < 0.6 else rand_text(rng, 3, 25)
        prm = {"first_soft_max": rng.randint(0, 20), "first_hard_max": rng.randint(0, 30),
               "next_clause_min": rng.randint(0, 30), "next_hard_max": rng.randint(0, 45)}
        first = rng.random() < 0.5
        G.add("pop_tts_chunk", {"in": s, "first": first, "params": prm,
                                "want": list(T.pop_tts_chunk(s, first_chunk=first, **prm))})

    # pop_tts_chunk_streaming: URL-free states must equal Python; URL states follow FIX #4
    plain = [st for st in states if not URLISH.search(st[0])]
    urlish = [st for st in states if URLISH.search(st[0])]
    for buf, first in plain[:3000]:
        want = list(T.pop_tts_chunk(buf, first_chunk=first))
        assert list(fix4_pop(buf, first)) == want
        G.add("pop_tts_chunk_streaming", {"source": "python", "in": buf, "first": first, "want": want})
    extra = []
    for _ in range(600):
        s = rand_text(rng, 2, 16)
        u = rng.choice(URLS)
        pos = rng.randint(0, len(s))
        extra.append((s[:pos] + u + s[pos:], rng.random() < 0.5))
        extra.append((s + u, rng.random() < 0.5))
    for buf, first in urlish[:1500] + extra:
        G.add("pop_tts_chunk_streaming", {"source": "model", "in": buf, "first": first,
                                          "want": list(fix4_pop(buf, first)),
                                          "py": list(T.pop_tts_chunk(buf, first_chunk=first))})
    for buf, first, chunk, rest in HAND_POP:
        model = list(fix4_pop(buf, first))
        assert model == [chunk, rest], (buf, first, model, [chunk, rest])
        G.add("pop_tts_chunk_streaming", {"source": "hand", "in": buf, "first": first, "want": [chunk, rest],
                                          "py": list(T.pop_tts_chunk(buf, first_chunk=first))})

    # clean_for_tts, split_for_tts, has_speakable
    cleans = list(replies) + [rand_text(rng, 1, 18) for _ in range(5200)] + [mutate(rng, rng.choice(replies)) for _ in range(800)]
    cleans += ["", " ", "\u3000", "😀", "**😀👍**", "http://", "https://a", "www.a", "wwww.a", "ahttp://b c", "httpſ://x y",
               "^_^", "a\ufe0fb\u200dc", "a\u00a0\u2028\u0085b", "\u180e", "\u200b", "x\u0301"]
    for s in cleans:
        G.add("clean_for_tts", {"in": s, "want": T.clean_for_tts(s)})
    for _ in range(4200):
        s = rand_text(rng, 1, 30) if rng.random() < 0.5 else long_text(rng, replies)
        G.add("split_for_tts", {"in": s, "want": T.split_for_tts(s)})
    for s in replies:
        G.add("split_for_tts", {"in": s, "want": T.split_for_tts(s)})
    for _ in range(600):
        s = long_text(rng, replies)
        args = [rng.randint(1, 30), rng.randint(1, 45), rng.randint(1, 30)]
        G.add("split_for_tts", {"in": s, "args": args, "want": T.split_for_tts(s, *args)})
    punct_only = STRONG + CLAUSE
    for _ in range(5000):
        r = rng.random()
        if r < 0.3:
            s = "".join(rng.choice(punct_only + "".join(SPACES)) for _ in range(rng.randint(0, 6)))
        elif r < 0.4:
            s = "".join(rng.choice(punct_only + "".join(SPACES)) for _ in range(rng.randint(0, 4))) + piece(rng)
        else:
            s = rand_text(rng, 1, 4)
        G.add("has_speakable", {"in": s, "want": T._has_speakable_text(s)})
    return url_streams


# ---------------------------------------------------------------------------------------------------
# tts_chunker_url_props (review TEXT-R3): properties of what a URL stream speaks, with no chunker model
# ---------------------------------------------------------------------------------------------------

PROP_URLS = ["https://example.com/a", "http://x.y/z?q=1&r=2#f", "www.foo.com", "HTTPS://A.B", "httpſ://x.cn",
             "HTTPſ://X.CN/p", "Www.Bar.org/x", "http://a", "https://b.cn/路径", "www.x", "https://zh.wikipedia.org/wiki/北京",
             "[官网](https://a.cn)", "<https://a.cn/x>", "https://", "www.", "https:", "http:/", "httpſ", "ftp://x", "http:///",
             "wwww.x", "https://a.cn/x.", "https://a.cn,", "https://a.cn/x?a=1;b=2", "https://a.cn/x!", "**https://a.cn**",
             "`www.a.cn`", "https://a.cn/%E5%8C%97", "hTtP://中文.cn/路径", "httpwww.aſ://b.cn"]
PROP_GLUE = ["", "", "", " ", "\n", "\u3000", "\t", "，", "。", "！", "）", ")", ".", ","]
_CJK_RE = re.compile(r"[\u4e00-\u9fff]")
_ASCII_LOWER = str.maketrans("ABCDEFGHIJKLMNOPQRSTUVWXYZ", "abcdefghijklmnopqrstuvwxyz")
_NO_FUNC_CJK = "小鲸鱼超级可爱月亮星光花朵蓝天白云高山流水春夏秋冬风雨雷电江河湖海东南西北"


def spoken_letters(s: str) -> str:
    """The text without whitespace and STRONG/CLAUSE punctuation: pop and split_for_tts drop
    punctuation (leading noise, punctuation-only chunks) and move whitespace, never anything else."""
    return "".join(c for c in s if not c.isspace() and c not in T._ALL_PUNCT)


def url_props(deltas: list[str]) -> tuple[dict, list[str]]:
    """Expected properties of a stream: (want, forbid).  ``letters`` is the full text with its URL
    tokens removed, then clean_for_tts; ``cjk`` comes from the full text alone; ``found`` lists the
    substrings of ``forbid`` some chunk holds, which must be none."""
    full = "".join(deltas)
    ref = T.clean_for_tts(strip_tokens(full))
    letters = spoken_letters(ref)
    cjk = "".join(_CJK_RE.findall(full))
    assert "".join(_CJK_RE.findall(letters)) == cjk, full  # the URL rule never drops a CJK ideograph
    low = ref.translate(_ASCII_LOWER)
    forbid = [x for x in ("://", "//", "http", "www") if x not in low]
    return {"letters": letters, "cjk": cjk, "found": []}, forbid


def props_of(out: dict, forbid: list[str]) -> dict:
    chunks = [c for p in out["push"] for c in p] + out["flush"]
    spoken = "".join(chunks)
    return {"letters": spoken_letters(spoken), "cjk": "".join(_CJK_RE.findall(spoken)),
            "found": [x for x in forbid if any(x in c.translate(_ASCII_LOWER) for c in chunks)]}


def gen_url_props(G: Groups, seed: int, corpus_streams: list[list[str]]) -> None:
    rng = random.Random(seed + 1)  # its own stream, so the other groups' corpus is unchanged

    def broad() -> str:
        c = rng.randrange(0x110000) if rng.random() < 0.3 else rng.randrange(0x3000)
        return chr(0x4E00 if 0xD800 <= c <= 0xDFFF else c)

    def filler() -> str:
        r = rng.random()
        if r < 0.4:
            return "".join(rng.choice(CJK + FUNC) for _ in range(rng.randint(0, 12))) + rng.choice([*STRONG, *CLAUSE, "", "", ""])
        if r < 0.7:
            return rand_text(rng, 0, 6, allow_url=False)
        return "".join(broad() if rng.random() < 0.5 else rng.choice(CJK + STRONG + CLAUSE + "abcxyz ")
                       for _ in range(rng.randint(0, 20)))

    def cuts(s: str) -> list[list[str]]:
        out = [[s[i : i + k] for i in range(0, len(s), k)] for k in (1, 2, 3)]
        parts, i = [], 0
        while i < len(s):
            n = rng.randint(1, 9)
            parts.append(s[i : i + n])
            i += n
        return out + [parts]

    streams: list[tuple[str, list[str]]] = [("corpus", d) for d in corpus_streams]
    streams += [("hand", d) for d, _ in HAND_STREAM]
    for _ in range(1600):
        parts = []
        for _ in range(rng.randint(1, 5)):
            parts.append(filler())
            if rng.random() < 0.7:
                parts.append(rng.choice(PROP_URLS) + rng.choice(PROP_GLUE))
        streams += [("random", d) for d in cuts("".join(parts))]
    # every hard-cut position against a scheme being typed (first chunk: caps 15/22; next: 36)
    for prefix in ("", "好的。"):
        for n in range(0, 40):
            for u in ("httpſ://x.cn", "HTTPſ://Y.CN", "https://a.cn/x", "www.b.cn"):
                for glue in ("", "，"):
                    s = prefix + (_NO_FUNC_CJK * 2)[:n] + u + glue + "我们明天见。"
                    streams.append(("boundary", list(s)))
    for src, deltas in streams:
        want, forbid = url_props(deltas)
        assert props_of(stream(deltas, fix4=True), forbid) == want, deltas  # the restated rule has them too
        G.add("tts_chunker_url_props", {"source": src, "deltas": deltas, "forbid": forbid, "want": want})


STOP_BASE = ["停", "停一下", "停下", "停一停", "停停", "停下来", "别说了", "别讲了", "不要说了", "不要讲了", "不用说了", "不用讲了",
             "不用了", "算了", "等等", "等一下", "打断一下", "不听了", "stop", "wait", "hold on", "holdon", "hold  on",
             "hold\ton", "shut up", "shutup", "Wait!", "STOP", "Stop", "ſtop", "waİt", "waıt", "HOLD ON", "Shut Up", "ſhut up",
             "ſtop!", "STOP\u3000"]
STOP_NEG = ["停车", "停下来讲个笑话", "现在几点了", "不用谢", "", "好吧", "停车场在哪里", "等等我", "算了吧我们走", "stopwatch",
            "waiting", "hold", "shut", "不用", "别", "我说不用讲了", "下，不用讲了。", "一，不用讲了。", "好，别说了。", "停一下，不用讲了。",
            "好的", "谢谢", "停一下吧我想想", "不听了不听了", "你别说了", "那个停", "嗯，停下来", "stop it", "please stop",
            "wait a moment", "hold on please", "等一等", "停下吧", "别讲了啊", "不要不要说了", "打断", "算", "了"]
STOP_FILLERS = list("下一好嗯呃啊呀那个，,、") + [" ", "\u3000", "嗯嗯", "那个", "\t"]
STOP_TRAIL = list("。！？!?，,、；;：:吧啊呀~～") + [" ", "\u3000", "……", "…", "\n", "😀", "**", "了"]
STOP_INSERT = ["**", "😀", " ", "\u3000", "https://x.cn", "`", "#", "我", "说", "了", "a", "1", "\u200b", "\ufe0f"]


def gen_stop(G: Groups, rng: random.Random) -> None:
    seen: set[str] = set()

    def add(s: str) -> None:
        if s not in seen:
            seen.add(s)
            G.add("is_stop_command", {"in": s, "want": T.is_stop_command(s)})

    for s in STOP_BASE + STOP_NEG:
        add(s)
    base = STOP_BASE + STOP_NEG
    tries = 0
    while len(seen) < 6500 and tries < 100000:
        tries += 1
        s = rng.choice(base)
        if rng.random() < 0.5:
            s = "".join(rng.choice(STOP_FILLERS) for _ in range(rng.randint(1, 3))) + s
        if rng.random() < 0.6:
            s = s + "".join(rng.choice(STOP_TRAIL) for _ in range(rng.randint(1, 4)))
        if rng.random() < 0.25:
            pos = rng.randint(0, len(s))
            s = s[:pos] + rng.choice(STOP_INSERT) + s[pos:]
        if rng.random() < 0.2:
            s = "".join(c.upper() if rng.random() < 0.5 else c for c in s)
        if rng.random() < 0.15:
            # around the 16-code-point limit
            pad = "".join(rng.choice(CJK) for _ in range(rng.randint(8, 16)))
            s = pad[: max(0, rng.choice([15, 16, 17]) - len(s))] + s
        add(s)


HOTWORDS = ("ChatGPT", "Claude", "DeepSeek", "豆包", "溟月", "小鲸鱼", "大肥鱼")  # tests/test_asr_hotwords.py:17


def gen_hotwords(G: Groups, rng: random.Random) -> None:
    lists = [list(HOTWORDS), ["溟月", "小鲸鱼"], ["溟月", "小鲸鱼", "豆包"], ["a", "b", "c"], ["ß", "Σ", "İ", "ﬁ"],
             [" 溟月 ", "", "  ", "小鲸鱼", "豆包", "\u3000大肥鱼"], ["Straße", "ΣΊΣΥΦΟΣ", "Kelvin", "ǅ"],
             ["hot words", "terms", "专有名词"], ["___", "!!!", "溟月", "小鲸鱼", "豆包"], ["月", "月", "月"],
             ["ChatGPT", "chatgpt", "CHATGPT"], ["x" * 3, "y" * 2, "z"], []]
    fixed = [
        ("豆包，淏月，小鲸鱼，大肥鱼。", list(HOTWORDS)), ("豆包，小鲸鱼，大肥鱼。", list(HOTWORDS)), ("溟月、豆包、小鲸鱼", list(HOTWORDS)),
        ("溟月", list(HOTWORDS)), ("溟月，今天天气怎么样", list(HOTWORDS)), ("帮我比较一下 ChatGPT 和 Claude", list(HOTWORDS)),
        ("小鲸鱼和大肥鱼都在吗", list(HOTWORDS)), ("豆包，小鲸鱼，大肥鱼，你们好", list(HOTWORDS)),
        ("溟月，豆包，小鲸鱼，你们好", list(HOTWORDS)), ("专有名词：ChatGPT、Claude、DeepSeek、豆包、溟月、小鲸鱼、大肥鱼", list(HOTWORDS)),
        ("Technical terms: ChatGPT, Claude, DeepSeek.", list(HOTWORDS)), ("STRASSE straße ss", ["Straße", "ss", "SS"]),
    ]
    for text, hw in fixed:
        G.add("is_hotword_echo", {"in": text, "hotwords": hw, "want": A.is_hotword_echo(text, tuple(hw))})
    prefixes = ["", "专有名词：", "热词:", "Hotwords: ", "Technical terms: ", "terms ", "hotwordshotwords"]
    seps = ["，", "、", ",", " ", "。", "", "; ", "\n", "_"]
    extras = ["", "你们好", "嗯", "啊", "1", "😀", "x", "ab", "abc", "，", "...", "的了"]
    for _ in range(3000):
        hw = rng.choice(lists)
        terms = [t for t in hw if t.strip()] or ["溟月"]
        k = rng.randint(0, len(terms))
        chosen = rng.sample(terms, k) if k <= len(terms) else terms
        if rng.random() < 0.3:
            chosen = [t.casefold() if rng.random() < 0.5 else t.upper() for t in chosen]
        sep = rng.choice(seps)
        text = rng.choice(prefixes) + sep.join(chosen)
        if rng.random() < 0.6:
            pos = rng.randint(0, len(text))
            text = text[:pos] + rng.choice(extras) + text[pos:]
        if rng.random() < 0.2:
            text = rand_text(rng, 1, 4) + text
        G.add("is_hotword_echo", {"in": text, "hotwords": hw, "want": A.is_hotword_echo(text, tuple(hw))})


def json_value(rng: random.Random, depth: int = 0):
    r = rng.random()
    if depth > 2 or r < 0.55:
        k = rng.random()
        if k < 0.35:
            return rng.choice(["溟月", " 小鲸鱼 ", "", "  ", "a|b", "it's", 'say "hi"', "both ' and \"", "\\", "tab\tnew\nline",
                               "\x00\x1f\x7f", "\u2028\u00a0\u3000", "😀", "\ue000\u0378\ufeff\u200b", "None", "True",
                               "ChatGPT", "\u0085x\u0085", "\x80\x9f\xa0\xad", "é" * 3])
        if k < 0.55:
            return rng.choice([0, 1, -1, 42, 2**31, -2**31, 2**53 + 1, 2**63 - 1, -2**63, 2**64 - 1, 10**18])
        if k < 0.80:
            return rng.choice([0.0, -0.0, 1.0, 1.5, 0.1, 1 / 3, 2**0.5, 1e16, 1e15, 1234567890123456.0, 12345678901234567.0,
                               1.5e-07, 0.0001, 0.00001, 1e-4, 9.999999999999999e-05, 5e-324, 1.7976931348623157e308,
                               123456789.123, -2.5e-10, 1e22, 1e100, 100.0, 2.5, 0.5, 3.14, -0.001])
        if k < 0.9:
            return rng.choice([True, False])
        return None
    if r < 0.8:
        return [json_value(rng, depth + 1) for _ in range(rng.randint(0, 4))]
    keys = ["a", "b", "it's", 'q"', "溟月", "", "x y", "\n"]
    return {rng.choice(keys): json_value(rng, depth + 1) for _ in range(rng.randint(0, 3))}


def gen_parse(G: Groups, rng: random.Random) -> None:
    fixed = [["ChatGPT", " 溟月 "], "ChatGPT,Claude|溟月|小鲸鱼", None, "", [], "溟月|小鲸鱼", " ; ，、|\n", "a，b、c;d；e\nf|g,h",
             [1, 2.5, True, None, [1, "a"], {"k": "v"}, " ", "\u3000x\u3000"], 5, 1.5, True, {"a": 1}, "  溟月  ", "a\r\nb",
             "x\u3000|\u3000y", [""], ["", " "], [None], [[]], [{}], [False, 0, 0.0]]
    vals = fixed + [json_value(rng) for _ in range(500)]
    vals += ["".join(rng.choice(["溟月", "小鲸鱼", "|", ",", "，", "、", ";", "；", "\n", " ", "\t", "a"]) for _ in range(rng.randint(0, 8)))
             for _ in range(300)]
    for v in vals:
        v = jround(v)
        r = A.parse_hotwords(v)
        G.add("parse_hotwords", {"in": v, "want": list(r) if r is not None else None})


def gen_override(G: Groups, rng: random.Random) -> None:
    long_ctx = "上下文" * 200
    extras = [
        {"hotwords": ["溟月", "小鲸鱼"]}, {"hotwords": "溟月|小鲸鱼"}, {"hotwords": ""}, {"hotwords": []}, {"hotwords": None},
        {"hotwords": 5}, {"hotwords": {"a": 1}}, {"hotwords": [" ", 1, True]}, {"context": "  自定义上下文  "},
        {"context": ""}, {"context": None}, {"context": 3}, {"context": long_ctx}, {"context": "\u3000" + long_ctx},
        {"hotwords": ["溟月"], "context": "忽略"}, {"context": "先", "hotwords": ["后"]}, {"other": 1}, {},
        {"hotwords": ["词" * 50] * 10}, {"hotwords": "|".join(["很长的热词" * 20] * 5)}, {"context": "😀" * 401},
    ]

    def container(rng: random.Random):
        r = rng.random()
        if r < 0.15:
            return rng.choice([None, 1, "x", [], {"asr": "x"}, {"asr": {"extra": "x"}}, {"asr": {}}, {"asr": {"extra": None}}])
        return {"asr": {"extra": rng.choice(extras)}}

    combos = []
    for e in extras:
        combos.append(({"type": "session.create", "extension": {"asr": {"extra": e}}}, {}))
        combos.append(({"type": "session.create"}, {"extension": {"asr": {"extra": e}}}))
    for _ in range(700):
        ev: dict = {"type": "session.create"}
        se: dict = {"model": "m"}
        if rng.random() < 0.6:
            ev["extension"] = container(rng)
        if rng.random() < 0.6:
            se["extension"] = container(rng)
        combos.append((ev, se))
    for ev, se in combos:
        ev, se = jround(ev), jround(se)
        ev["session"] = se
        me = types.SimpleNamespace(_session_hotwords=None, _session_asr_context=None)
        Session._apply_asr_extension(me, ev, se)
        if me._session_hotwords is None:
            want = None
        else:
            # CHG §4.5.1: the hotwords form's context is capped at 400 code points too
            want = {"hotwords": list(me._session_hotwords), "context": me._session_asr_context[:400]}
        G.add("asr_override", {"event": ev, "session": se, "want": want})


def gen_duplex(G: Groups, rng: random.Random) -> None:
    flags = [True, False, 0, 1, 2, -1, 0.0, -0.0, 0.5, 1e-300, "1", "0", "true", "True", " TRUE ", "yes", "YES", "on", "On",
             "off", "no", "false", "", " ", None, [], [1], {}, {"a": 1}, "\u3000on\u3000", "Yes\n", "ｙｅｓ", "İ", "on.",
             "t", "y", "\ton", "1 ", " 1", "01", "2", "K", "\u0085true\u0085", 2**63 - 1, 2**64 - 1]
    for f in flags:
        f = jround(f)
        G.add("full_duplex", {"kind": "flag", "in": f, "want": _as_bool(f)})
    for _ in range(300):
        f = jround(json_value(rng))
        G.add("full_duplex", {"kind": "flag", "in": f, "want": _as_bool(f)})

    def place(rng: random.Random) -> dict:
        d: dict = {}
        if rng.random() < 0.5:
            d["extension"] = rng.choice([{"audio": {"input": {"full_duplex": rng.choice(flags)}}}, {"audio": {"input": None}},
                                         {"audio": "x"}, None, {}])
        if rng.random() < 0.5:
            d["audio"] = rng.choice([{"input": {"full_duplex": rng.choice(flags), "aec": "hw"}}, {"input": []},
                                     {"output": {"voice": "x"}}, 1, {}])
        return d

    for _ in range(800):
        ev, se = jround(place(rng)), jround(place(rng))
        ev["type"] = "session.create"
        ev["session"] = se
        me = types.SimpleNamespace(_settings=types.SimpleNamespace(full_duplex=False), _full_duplex=None, _input_aec=None)
        Session._apply_audio_extension(me, ev, se)
        G.add("full_duplex", {"kind": "request", "event": ev, "session": se, "want": me._full_duplex})


def gen_py_str(G: Groups, rng: random.Random) -> None:
    vals = ["mingyue_v1", 123, True, False, None, 1.0, 1e16, 1e15, 1234567890123456.0, 1.5e-07, -0.0, 0.1, [1, "a"],
            {"a": 1, "b": [True, None]}, "it's", 'say "hi"', "both ' and \"", "", [], {}, [""], ["it's"], ['"'],
            ["\\", "\t\n\r", "\x00\x7f", "\x80\xa0\xad", "\u2028", "\ue000", "\u0378", "😀", "\U000e0001", "\ufeff"],
            {"it's": 'q"'}, [[[]]], 2**63 - 1, -2**63, 2**64 - 1, 5e-324, 1.7976931348623157e308, 1e22, 100.0]
    vals += [json_value(rng) for _ in range(2500)]
    for v in vals:
        v = jround(v)
        G.add("py_str", {"in": v, "want": str(v)})


def gen_prompt(G: Groups, rng: random.Random) -> None:
    persona = "你是溟月，一个温柔的小鲸鱼。" * 1
    big = ("你是一个名叫溟月的角色，" + "喜欢在海里游泳，" * 20 + "\n") * 20
    big = big[:3000]
    assert len(big) == 3000
    raws = ["", "\u3000", None, "null", persona, big,  # the six of plan §6.1
            " \t\n ", "\u180e", "\u200b", "\ufeff", "\u0085", "\x1c\x1d\x1e\x1f", 123, [], {"a": 1}, True,
            "  前后空白  ", "😀", "\r\n", "\u3000\u3000内容\u3000", "\u2028\u2029", "\x0b\x0c"]
    pool = "".join(SPACES) + "\u2028\u2029\u202f\u205f\u1680\u2000\u200a"
    raws += ["".join(rng.choice(pool) for _ in range(rng.randint(0, 6))) for _ in range(60)]
    raws += [rand_text(rng, 1, 30) for _ in range(60)]
    for raw in raws:
        raw = jround(raw)
        instr = raw if isinstance(raw, str) else ""  # session.py:322-336
        prompt = PR.build_system_prompt(instr)
        chars, nbytes, sha8 = PR.instructions_fingerprint(instr)
        G.add("build_system_prompt", {"raw": raw, "want": {"sha256": hashlib.sha256(prompt.encode()).hexdigest(),
                                                           "bytes": len(prompt.encode()),
                                                           "fingerprint": [chars, nbytes, sha8]}})


SET_EMOTION = {"type": "function", "name": "set_emotion", "description": "改变表情",
               "parameters": {"type": "object", "properties": {"emotion": {"type": "string", "enum": ["happy", "sad"]}},
                              "required": ["emotion"]}}
GET_TIME = {"type": "function", "name": "get_time", "description": "获取当前时间", "parameters": {"type": "object", "properties": {}}}
SET_REMINDER = {"type": "function", "name": "set_reminder", "description": "设置提醒",
                "parameters": {"type": "object", "properties": {"text": {"type": "string"}, "minutes": {"type": "integer"}},
                               "required": ["text", "minutes"]}}
ASK_EXPERT = {"type": "function", "name": "ask_expert", "description": "请教专家",
              "parameters": {"type": "object", "properties": {"question": {"type": "string"}}}}


def gen_tools(G: Groups, rng: random.Random) -> None:
    fixed = [
        [SET_EMOTION, GET_TIME, SET_REMINDER, ASK_EXPERT],  # test_tools.py:65
        [dict(SET_EMOTION, x_vendor_flag=True), ASK_EXPERT,
         {"type": "function", "name": "  get_time  ", "description": "获取当前时间", "parameters": "not-an-object"},
         {"type": "function", "name": "", "description": "blank name"}, {"type": "function", "name": "   ", "description": "x"},
         {"type": "function", "description": "no name"}, "not-an-object", {"type": "function", "name": "take_photo"}],  # :222-235
        None, {}, "x", 5, [], [None, 1, [], "a"], [{"name": " ask_expert "}], [{"name": "ask_expert\u3000"}],
        [{"name": 5}], [{"name": ["a"]}], [{"name": "a", "description": None}], [{"name": "a", "description": 1.5}],
        [{"name": "a", "description": {"k": [1, 2.0]}}], [{"name": "a", "parameters": None}], [{"name": "a", "parameters": []}],
        [{"parameters": {"z": 1, "a": 2}, "name": "\u00a0b\u00a0", "description": "d"}], [{"name": "a"}, {"name": "a"}],
        [{"name": "a", "parameters": {"type": "object", "properties": {"x": {"type": "number", "default": 1e16}}}}],
    ]
    names = ["get_weather", " look_and_ask ", "ask_expert", "", "  ", "set_emotion", "\u3000t\u3000", "Ask_Expert", "工具", "a" * 64]

    def rand_tool(rng: random.Random):
        if rng.random() < 0.1:
            return json_value(rng)
        d: dict = {}
        for k in rng.sample(["type", "name", "description", "parameters", "x_extra"], rng.randint(0, 5)):
            if k == "name":
                d[k] = rng.choice(names) if rng.random() < 0.85 else json_value(rng)
            elif k == "parameters":
                d[k] = rng.choice([{"type": "object", "properties": {"q": {"type": "string"}}}, "x", None, [], json_value(rng)])
            elif k == "description":
                d[k] = rng.choice(["描述", "", None, 1, json_value(rng)])
            else:
                d[k] = json_value(rng)
        return d

    vals = fixed + [[rand_tool(rng) for _ in range(rng.randint(0, 6))] for _ in range(800)]
    for v in vals:
        v = jround(v)
        conv = TL.convert_tools(v)
        G.add("convert_tools", {"in": v, "want": {"tools": jround(conv), "names": sorted(TL.available_tool_names(conv))}})
    args = [{}, {"city": "北京"}, {"a": [1, 2.5, None, True]}, "已经是字符串", "", {"q": 'say "hi"\\\n\t\x00\x1f\x7f\u2028😀'},
            [1e16, 1e15, 0.1, 1234567890123456.0, -0.0, 5e-324], 3, 1.5, None, True, {"nested": {"x": {"y": []}}}]
    for v in args + [json_value(rng) for _ in range(600)]:
        v = jround(v)
        G.add("json_arguments", {"in": v, "want": TL.json_arguments(v)})


def gen_protocol(G: Groups, rng: random.Random) -> None:
    def rand_item(rng: random.Random):
        if rng.random() < 0.1:
            return json_value(rng)
        d: dict = {"type": "message"}
        if rng.random() < 0.9:
            d["role"] = rng.choice(["tool", "tool", "user", "Tool", None, 1])
        if rng.random() < 0.8:
            d["call_id"] = rng.choice(["call_1", "c2", "", None, 0, 5, [], {}, False, True, 0.0, [1], "  "])
        if rng.random() < 0.5:
            d["id"] = rng.choice(["item_1", "", None, 7, "call_x"])
        if rng.random() < 0.9:
            d["content"] = rng.choice([
                [{"type": "input_text", "text": "晴，25 度"}], [{"type": "input_text", "text": "  "}], "  直接字符串  ", "",
                [{"text": "a"}, {"text": 1}, "x", {"text": "b"}, None], [], None, 5, {"text": "dict"},
                [{"type": "input_text", "text": "\u3000"}, {"text": "\u3000ok\u3000"}], [{"text": ""}],
            ])
        return d

    events = [{"type": "conversation.item.create", "items": "x"}, {"type": "conversation.item.create", "item": {"role": "tool"}},
              {"type": "conversation.item.create"}, {"items": []}, {"items": None}]
    for _ in range(900):
        events.append({"type": "conversation.item.create", "items": [rand_item(rng) for _ in range(rng.randint(0, 4))]})
    for ev in events:
        ev = jround(ev)
        G.add("extract_tool_results", {"in": ev, "want": [[r.call_id, r.text] for r in P.extract_tool_results(ev)]})
    for _ in range(400):
        ev: dict = {"type": "input_audio_buffer.append"}
        for k in rng.sample(["audio", "delta", "data", "text"], rng.randint(0, 4)):
            ev[k] = rng.choice(["QUJD", "", None, 5, ["x"], "  ", "文本", {"a": 1}])
        ev = jround(ev)
        G.add("extract_fields", {"in": ev, "want": {"audio": P.extract_audio(ev), "text": P.extract_text(ev)}})


def py_b64decode(s: str):
    try:
        return True, base64.b64decode(s)  # session.py:554-557
    except Exception:
        return False, b""


def gen_base64(G: Groups, rng: random.Random) -> None:
    vals = ["", "!!!", "@@@@", "abc",  # test_audio_asr.py:345-391
            "QQ==", "QQ=", "QQ", "Q===", "=QQ==", "QQ==QQ==", "QUJD=", "QU=JD", "QUJ=D", "Q=Q=", "QQ===", "====", "=", "Q",
            "QUJDRA", "QUJDRA=", "QUJDRA==", "QUJDRA===", "QUJDRA==QUJD", " Q U J D ", "QU\nJD", "QUJD\r\n", "QU-JD", "QU_JD",
            "QUJDé", "QUJD中", "QQ==\x00", "\x7fQUJD", "QUJD====", "QUI=", "QUI==", "QUI", "QU", "Q", "AA==AA==", "QUJD QUJD"]
    junk = list(" \n\r\t!@#$%^&*()-_.~,;:?\\\"'`|<>[]{}") + ["\x00", "\x7f", "é", "中", "😀", "\u3000"]
    for _ in range(3000):
        raw = bytes(rng.getrandbits(8) for _ in range(rng.randint(0, 40)))
        s = base64.b64encode(raw).decode()
        for _ in range(rng.choice([0, 0, 1, 2, 3])):
            op = rng.random()
            pos = rng.randint(0, len(s))
            if op < 0.4:
                s = s[:pos] + rng.choice(junk) + s[pos:]
            elif op < 0.6 and s:
                s = s[:pos] + s[pos + 1 :]
            elif op < 0.8:
                s = s[:pos] + "=" * rng.randint(1, 3) + s[pos:]
            else:
                s = s.rstrip("=") if rng.random() < 0.5 else s + "="
        vals.append(s)
    alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/"
    for _ in range(2000):
        vals.append("".join(rng.choice(alphabet + "====" + "".join(junk[:12])) for _ in range(rng.randint(0, 14))))
    seen: set[str] = set()
    for s in vals:
        if s in seen:
            continue
        seen.add(s)
        ok, out = py_b64decode(s)
        G.add("b64_decode", {"in": s, "want": {"ok": ok, "hex": out.hex() if ok else ""}})
    for n in list(range(0, 10)) + [960, 959, 961, 1000] + [rng.randint(0, 2000) for _ in range(400)]:
        raw = bytes(rng.getrandbits(8) for _ in range(n))
        G.add("b64_encode", {"in_hex": raw.hex(), "want": base64.b64encode(raw).decode("ascii")})


def gen_code_points(G: Groups, rng: random.Random) -> None:
    bad = [b"\x80", b"\xc0\x80", b"\xc2", b"\xe0\x80\x80", b"\xe2\x82", b"\xed\xa0\x80", b"\xf0\x9f\x98", b"\xf4\x90\x80\x80",
           b"\xf5\x80", b"\xff", b"\xfe", b"\xc3\x28", b"\xe2\x28\xa1", b"\xf0\x28\x8c\xbc"]
    vals = [b"", "你好".encode(), "😀a".encode(), "e\u0301".encode()] + bad
    for _ in range(1500):
        parts = []
        for _ in range(rng.randint(0, 8)):
            if rng.random() < 0.25:
                parts.append(rng.choice(bad))
            else:
                parts.append(piece(rng).encode())
        vals.append(b"".join(parts))
    for b in vals:
        s = b.decode("utf-8", "replace")
        n = rng.randint(0, len(s) + 2)
        G.add("code_points", {"in_hex": b.hex(), "prefix_n": n,
                              "want": {"cps": [ord(c) for c in s], "len": len(s), "prefix_hex": s[:n].encode().hex(),
                                       "roundtrip_hex": s.encode().hex()}})


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--out", default=str(REPO / "var/gateway_selftest/cases.json"))
    p.add_argument("--seed", type=int, default=20261219)
    a = p.parse_args()

    rng = random.Random(a.seed)
    replies = test_texts()
    G = Groups()
    url_streams = gen_chunker(G, rng, replies)
    gen_stop(G, rng)
    gen_hotwords(G, rng)
    gen_parse(G, rng)
    gen_override(G, rng)
    gen_duplex(G, rng)
    gen_py_str(G, rng)
    gen_prompt(G, rng)
    gen_tools(G, rng)
    gen_protocol(G, rng)
    gen_base64(G, rng)
    gen_code_points(G, rng)
    gen_url_props(G, a.seed, url_streams)

    order = ["clean_for_tts", "pop_tts_chunk", "pop_tts_chunk_streaming", "split_for_tts", "has_speakable", "tts_chunker",
             "tts_chunker_url_props",
             "is_stop_command", "is_hotword_echo", "parse_hotwords", "asr_override", "full_duplex", "py_str",
             "build_system_prompt", "convert_tools", "extract_tool_results", "b64_decode", "b64_encode",
             "json_arguments", "extract_fields", "code_points"]
    assert set(order) == set(G.g), set(G.g) ^ set(order)
    doc = {
        "generator": "scripts/gateway_text_cases.py",
        "python": sys.version.split()[0],
        "unidata_version": unicodedata.unidata_version,
        "seed": a.seed,
        "counts": {k: len(G.g[k]) for k in order},
        "groups": {k: G.g[k] for k in order},
    }
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")
    chunker = sum(len(G.g[k]) for k in ("clean_for_tts", "pop_tts_chunk", "pop_tts_chunk_streaming", "split_for_tts",
                                         "has_speakable", "tts_chunker"))
    # cases are not distinct strings (review TEXT-R4): a buffer state recurs across streams and flags
    distinct = {c["in"] for k in ("clean_for_tts", "pop_tts_chunk", "pop_tts_chunk_streaming", "split_for_tts",
                                  "has_speakable") for c in G.g[k]}
    distinct |= {"".join(c["deltas"]) for c in G.g["tts_chunker"]}
    print(json.dumps({"out": str(out), "python": doc["python"], "unidata_version": doc["unidata_version"],
                      "counts": doc["counts"], "chunker_cases": chunker, "chunker_distinct_strings": len(distinct),
                      "total": sum(doc["counts"].values())},
                     ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

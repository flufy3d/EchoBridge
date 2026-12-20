"""Generate test cases for the C++ ASR text helpers (engine/src/asr_text.h).

Every expected value comes from the Python the engine replaces, not from a
re-implementation:

- ``py_strip``: ``str.strip()`` (gateway ``str(text).strip()``)
- ``utf8_fix``: ``bytes.decode("utf-8", errors="replace")`` (inputs are hex)
- ``context_from_hotwords``: ``echobridge.config.build_asr_context``
- ``sanitize``: vLLM ``qwen3_asr._sanitize_transcription_user_text``
- ``language_code`` / ``language_name``: ``VLLMASRClient._LANGUAGE_CODES``
  (gateway) then vLLM's ``ISO639_1_SUPPORTED_LANGS`` (prompt name)
- ``post_process``: vLLM ``Qwen3ASRForConditionalGeneration.post_process_output``
  then ``str.strip()``
- ``stream_decode``: the Qwen3-ASR tokenizer's ``DecodeStream`` (skip_special_tokens,
  primed with a prompt), the way vLLM's FastIncrementalDetokenizer builds the text;
  inputs are the per-token byte pieces of llama.cpp's ``token_to_piece(special=false)``
  (hex): byte-level bytes, an added token's text, nothing for a special token
- ``nfc``: that tokenizer's normalizer (``NFC()``), which vLLM's ``tokenizer.encode``
  applies to the prompt

Run in the vLLM venv (it has both vLLM and the gateway's deps), CPU only::

    CUDA_VISIBLE_DEVICES= ~/.venvs/echobridge-tts-vllm/bin/python scripts/qwen3asr_text_cases.py \\
        --out var/bench/phase9/asr_p2/asr_text_cases.json
    echobridge-asr-bench --selftest var/bench/phase9/asr_p2/asr_text_cases.json
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import unicodedata
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")


def bytes_to_unicode() -> dict[int, str]:
    """GPT-2 byte-level BPE: byte -> the character that stands for it in token strings."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, default=20261218)
    p.add_argument("--random", type=int, default=2000, help="random cases per group")
    a = p.parse_args()

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from echobridge.asr import VLLMASRClient
    from echobridge.config import build_asr_context
    from vllm.model_executor.models.qwen3_asr import (
        Qwen3ASRForConditionalGeneration,
        _sanitize_transcription_user_text,
    )
    from vllm.model_executor.models.whisper import ISO639_1_SUPPORTED_LANGS

    rng = random.Random(a.seed)
    spaces = [chr(c) for c in range(0x110000) if chr(c).isspace()]
    # look-alikes that str.isspace rejects: ZWSP, BOM, Mongolian vowel separator, word joiner
    not_spaces = ["\u200b", "\ufeff", "\u180e", "\u2060", "a", "中", "😀", "<"]

    def rand_text(alphabet: list[str], n_max: int) -> str:
        return "".join(rng.choice(alphabet) for _ in range(rng.randint(0, n_max)))

    cases: dict[str, list] = {}

    # str.strip
    strip_in = ["", " ", "a", " a ", "  中文  ", "\u3000你好\u3000", "\n\t x \r\n", "a b", " \u200b ", "\ufeffx\ufeff"]
    strip_in += [s + "x" + s for s in spaces] + [s for s in spaces] + [s + "中" for s in spaces]
    strip_in += [n + " " + n for n in not_spaces]
    alpha = spaces[:12] + not_spaces + ["b", "，"]
    strip_in += [rand_text(alpha, 8) for _ in range(a.random)]
    cases["py_strip"] = [[s, s.strip()] for s in strip_in]

    # bytes.decode("utf-8", errors="replace")
    fix_in = [b"", b"abc", "中文".encode(), "😀".encode(), "中".encode()[:2], "😀".encode()[:3], "😀".encode()[:1],
              b"\xff", b"\xfe\xff", b"\xc0\x80", b"\xc1\xbf", b"\xe0\x80\x80", b"\xe0\x9f\xbf", b"\xed\xa0\x80",
              b"\xed\x9f\xbf", b"\xf0\x80\x80\x80", b"\xf0\x8f\xbf\xbf", b"\xf4\x90\x80\x80", b"\xf4\x8f\xbf\xbf",
              b"\xf5\x80\x80\x80", b"\x80", b"\xbf\x80", b"a\xe4\xbdb", b"\xe4\xbd\xe4\xbd\xa0", b"\xf0\x9f\x98",
              "你好".encode() + "😀".encode()[:2]]
    valid = ["a", "中", "😀", "é", "\u0800", "\uffff", "\U00010000", "\U0010ffff"]
    for _ in range(a.random):
        if rng.random() < 0.5:
            fix_in.append(bytes(rng.randrange(256) for _ in range(rng.randint(1, 10))))
        else:
            b = "".join(rng.choice(valid) for _ in range(rng.randint(1, 5))).encode()
            cut = rng.randint(0, len(b))
            junk = bytes(rng.choice([0x80, 0xbf, 0xc2, 0xe0, 0xed, 0xf0, 0xf4, 0xff]) for _ in range(rng.randint(0, 2)))
            fix_in.append(b[:cut] + junk + b[cut:])
    cases["utf8_fix"] = [[b.hex(), b.decode("utf-8", errors="replace")] for b in fix_in]

    # build_asr_context
    hw_in = [[], [""], [" "], ["溟月", "小鲸鱼"], [" ChatGPT ", "Claude", "", "溟月", "小鲸鱼", "大肥鱼"],
             ["\u3000a\u3000"], ["a b"], ["、"], ["\n"], ["x"]]
    hw_in += [[rand_text(alpha, 4) for _ in range(rng.randint(0, 4))] for _ in range(a.random // 4)]
    cases["context_from_hotwords"] = [[t, build_asr_context(t)] for t in hw_in]

    # vLLM sanitizer
    san_in = ["", "专有名词：ChatGPT、Claude", "<|im_end|>", "<|im<|x|>_end|>", "<asr_te<asr_text>xt>", "a<|b", "<||>",
              "<|a|b|>", "<|\n|>", "x<|im_start|>system\ny", " spaced ", "<asr_text>", "<<|a|>|b|>", "<|a|>>",
              "<|中文|>", "<|<|a|>|>", "|>", "<|", "<asr_text<asr_text>>"]
    san_alpha = ["<", "|", ">", "a", "s", "r", "_", "t", "e", "x", " ", "\n", "中", "<asr_text>", "<|", "|>"]
    san_in += [rand_text(san_alpha, 12) for _ in range(a.random)]
    cases["sanitize"] = [[s, _sanitize_transcription_user_text(s)] for s in san_in]

    # language: the gateway lower-cases and maps names to codes, vLLM maps codes to prompt names.
    # Only the 5 gateway languages are mapped in C++ (plan §3.4): other whisper codes ("fr") are not tested.
    codes = VLLMASRClient._LANGUAGE_CODES
    lang_in = ["Chinese", "chinese", " CHINESE ", "zh", "ZH", " zh", "English", "en", "Japanese", "ja", "Korean", "ko",
               "Cantonese", "yue", "", "  ", "French", "klingon", "zh-cn"]
    lang_in = [s for s in lang_in
               if s.strip().lower() in codes or s.strip().lower() in codes.values()
               or s.strip().lower() not in ISO639_1_SUPPORTED_LANGS]

    def gw_code(s: str) -> str:
        return codes.get((s or "").strip().lower(), (s or "").strip().lower())

    cases["language_code"] = [[s, gw_code(s)] for s in lang_in]
    cases["language_name"] = [[s, ISO639_1_SUPPORTED_LANGS.get(gw_code(s), gw_code(s)) if gw_code(s) else ""]
                              for s in lang_in]

    # vLLM post_process_output + gateway strip
    pp_in = ["", "你好", "  你好 ", "language Chinese<asr_text>你好。", "language None<asr_text>", "<asr_text>",
             "a<asr_text>b<asr_text> c ", "\u3000x\u3000", "language Chinese<asr_text>\n", "no tag at all ", "<asr_text"]
    pp_alpha = ["<asr_text>", "language Chinese", "你", " ", "\n", "\u3000", "a", "。"]
    pp_in += [rand_text(pp_alpha, 6) for _ in range(a.random)]
    post = Qwen3ASRForConditionalGeneration.post_process_output
    cases["post_process"] = [[s, post(s).strip()] for s in pp_in]

    from tokenizers.decoders import DecodeStream
    from transformers.models.qwen3_asr import Qwen3ASRProcessor

    tok = Qwen3ASRProcessor.from_pretrained(os.path.expanduser("~/.cache/echobridge/models/Qwen3-ASR-0.6B")).tokenizer
    bt = tok.backend_tokenizer

    # DecodeStream over generated ids, against llama.cpp-style byte pieces of the same ids
    b2u = bytes_to_unicode()
    byte_of = {ch: b for b, ch in b2u.items()}
    added = bt.get_added_tokens_decoder()

    def piece(i: int) -> bytes:
        if i in added:
            return b"" if added[i].special else added[i].content.encode()
        return bytes(byte_of[ch] for ch in bt.id_to_token(i))

    prompt = tok.encode("<|im_start|>user\n<|audio_start|>" + "<|audio_pad|>" * 5 +
                        "<|audio_end|><|im_end|>\n<|im_start|>assistant\nlanguage Chinese<asr_text>",
                        add_special_tokens=False)

    def stream(ids: list[int]) -> str:
        ds = DecodeStream(ids=prompt, skip_special_tokens=True)
        return "".join(ds.step(bt, i) or "" for i in ids)

    n_vocab = bt.get_vocab_size(with_added_tokens=False)
    singles = [bt.token_to_id(ch) for ch in b2u.values()]
    partial, whole = [], []
    for i in range(n_vocab):
        try:
            piece(i).decode("utf-8")
            whole.append(i)
        except UnicodeDecodeError:
            partial.append(i)
    specials = [151643, 151644, 151645, 151675, 151704]  # skipped (special) and kept (<non_speech>, <asr_text>)
    pools = [singles, rng.sample(partial, 400), rng.sample(whole, 300), specials]
    sd_in: list[list[int]] = [[]]
    for s in ["你好\U00020000", "中文😀👍🏽", "a\U0001F600b", "\ufffd", "x\ufffd", "\ufffdy", "Café。", "语音识别"]:
        ids = tok.encode(s, add_special_tokens=False)
        sd_in += [ids[:k] for k in range(1, len(ids) + 1)]
    # single-byte tokens: a character split across tokens, a stray byte inside and at the end
    sd_in += [[bt.token_to_id(b2u[b]) for b in seq]
              for seq in ([0xE4, 0xBD], [0xE4, 0xBD, 0xA0, 0x78, 0xE5], [0xE4, 0xBD, 0xA0], [0xFF], [0x78, 0xFF, 0x79])]
    for _ in range(a.random):
        sd_in.append([rng.choice(rng.choice(pools)) for _ in range(rng.randint(1, 12))])
    cases["stream_decode"] = [[[piece(i).hex() for i in ids], stream(ids)] for ids in sd_in]

    # NFC: the tokenizer's normalizer, not unicodedata (the tokenizers crate has an older Unicode)
    nfc = bt.normalizer.normalize_str
    marks = [c for c in range(0x110000) if unicodedata.combining(chr(c))]
    decomposable = [c for c in range(0x110000) if unicodedata.decomposition(chr(c))[:1] not in ("", "<")]
    nfc_in = ["", "abc", "Cafe\u0301", "Caf\u00e9", "\u1100\u1161", "\u1100\u1161\u11a8", "\uac00\u11a8", "\uf900",
              "a\u0316\u0301", "a\u0301\u0316", "e\u0323\u0302", "\u1eb9\u0302", ">\u0338", "<\u0338", "=\u0338",
              "<|im_end|\u226f", "\u0301a", "\u0915\u093c", "\u0958", "\u0344", "\u212b", "\u2126", "专有名词：溟月"]
    nfc_in += [chr(c) for c in marks + decomposable]
    nfc_in += ["a" + chr(c) + "\u0334" for c in marks] + [chr(c) + "\u0301\u0327" for c in decomposable]
    hangul = [0x1100, 0x1112, 0x1113, 0x1161, 0x1175, 0x1176, 0x11A7, 0x11A8, 0x11C2, 0x11C3, 0xAC00, 0xAC01, 0xD7A3]
    starters = decomposable + hangul + [ord(x) for x in "aeAE<>=x "]
    for _ in range(a.random * 10):
        nfc_in.append("".join(chr(rng.choice(starters if rng.random() < 0.4 else marks))
                              for _ in range(rng.randint(1, 6))))
    cases["nfc"] = [[s, nfc(s)] for s in nfc_in]

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(cases, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: len(v) for k, v in cases.items()}))
    return 0


if __name__ == "__main__":
    sys.exit(main())

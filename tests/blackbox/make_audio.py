"""Generate the spoken fixtures the black-box suite feeds to the gateway.

The suite needs utterances with known content (stop phrases, a question, a long
monologue).  They are synthesized once with the mingyue voice and kept in
``var/blackbox-audio/`` (not in git).  Any TTS endpoint that speaks the
vLLM-Omni ``/v1/audio/speech`` dialect works:

    ~/.venvs/echobridge/bin/python tests/blackbox/make_audio.py \
        --url http://127.0.0.1:18802
"""

from __future__ import annotations

import argparse
import base64
import wave
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[2]

# name -> text.  Keep names stable: tests refer to them.
UTTERANCES = {
    "question": "你好呀，今天过得怎么样？",
    "weather": "明天北京的天气怎么样？",
    "story": "给我讲一个小故事吧，最好是关于一只小猫在下雨天找回家的路的故事，要温暖一点，结尾要开心。",
    "stop_tingyixia": "停一下。",
    "stop_bieshuole": "别说了。",
    "stop_suffix": "下，不用讲了。",
    "not_stop_haoba": "好吧。",
    "hotword": "溟月，你还记得小鲸鱼吗？",
    "thanks": "谢谢你。",
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:18802")
    parser.add_argument("--out", default=str(ROOT / "var" / "blackbox-audio"))
    parser.add_argument("--ref-audio", default=str(Path.home() / ".cache/echobridge/voices/mingyue/reference.wav"))
    parser.add_argument("--ref-text", default=str(Path.home() / ".cache/echobridge/voices/mingyue/reference.txt"))
    args = parser.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    ref_b64 = "data:audio/wav;base64," + base64.b64encode(Path(args.ref_audio).read_bytes()).decode()
    ref_text = Path(args.ref_text).read_text(encoding="utf-8").strip()
    with httpx.Client(timeout=120) as client:
        for name, text in UTTERANCES.items():
            for attempt in range(3):
                r = client.post(
                    args.url + "/v1/audio/speech",
                    json={"input": text, "task_type": "Base", "language": "Chinese", "response_format": "pcm",
                          "stream": False, "ref_audio": ref_b64, "ref_text": ref_text},
                    headers={"Authorization": "Bearer EMPTY"},
                )
                if r.status_code == 200 and r.content:
                    break
            r.raise_for_status()
            pcm = r.content
            # 300 ms of leading silence so VAD pre-roll never clips the onset.
            pcm = b"\x00\x00" * 7200 + pcm
            with wave.open(str(out / f"{name}.wav"), "wb") as handle:
                handle.setnchannels(1)
                handle.setsampwidth(2)
                handle.setframerate(24000)
                handle.writeframes(pcm)
            print(f"{name}: {len(pcm) / 48000:.2f} s  {text}")


if __name__ == "__main__":
    main()

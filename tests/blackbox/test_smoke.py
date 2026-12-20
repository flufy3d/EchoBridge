"""Harness self-check: the gateway comes up, accepts a session and answers."""

from __future__ import annotations

from .harness import Reply, load_pcm16k


async def test_voice_turn_round_trip(session, fake_llm):
    fake_llm.script(Reply(text="好的，我听到了。"))
    n = session.index()
    await session.say(load_pcm16k("phase5_question_16k.wav"))
    asr = await session.wait_for("conversation.item.input_audio_transcription.completed", after=n, timeout=30)
    assert asr.data["transcript"]
    done = await session.wait_for("response.done", after=n, timeout=60)
    assert done.data.get("status") == "completed"
    assert session.of_type("response.output_audio.delta")
    req = fake_llm.chat_requests()[-1]
    assert asr.data["transcript"] in req.last_user_text()

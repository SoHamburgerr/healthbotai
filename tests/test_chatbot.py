"""Unit tests for HealthBot AI configuration, history store, and Gemini client."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from healthcare_bot.config import build_system_instruction
from healthcare_bot.gemini_client import (
    GeminiServiceError,
    MissingAPIKeyError,
    generate_healthcare_reply,
)
from healthcare_bot.history_store import (
    create_session_id,
    delete_session,
    derive_session_title,
    format_transcript_json,
    format_transcript_markdown,
    format_transcript_text,
    list_sessions,
    load_session,
    save_session,
)


def test_build_system_instruction_includes_healthcare_and_language() -> None:
    prompt = build_system_instruction("Hindi (हिन्दी)")
    assert "HealthBot AI" in prompt
    assert "healthcare" in prompt.lower()
    assert "Hindi" in prompt


def test_session_persistence_roundtrip(tmp_path: Path) -> None:
    sid = create_session_id()
    messages = [
        {"role": "user", "content": "What helps a mild sore throat?", "timestamp": "10:00"},
        {"role": "assistant", "content": "Stay hydrated and rest.", "timestamp": "10:01"},
    ]
    saved_path = save_session(
        session_id=sid,
        messages=messages,
        language="English",
        model="gemini-2.5-flash",
        history_dir=tmp_path,
    )
    assert saved_path.exists()

    loaded = load_session(sid, history_dir=tmp_path)
    assert loaded is not None
    assert loaded["session_id"] == sid
    assert loaded["messages"] == messages
    assert loaded["title"] == "What helps a mild sore throat?"

    listed = list_sessions(history_dir=tmp_path)
    assert len(listed) == 1
    assert listed[0]["message_count"] == 2

    assert delete_session(sid, history_dir=tmp_path) is True
    assert load_session(sid, history_dir=tmp_path) is None


def test_derive_session_title_truncates_long_prompt() -> None:
    long_text = "A" * 80
    title = derive_session_title([{"role": "user", "content": long_text}])
    assert len(title) == 45
    assert title.endswith("...")


def test_transcript_exports_contain_messages() -> None:
    messages = [
        {"role": "user", "content": "How much water should I drink daily?", "timestamp": "12:00"},
        {"role": "assistant", "content": "Fluid needs vary by activity and climate.", "timestamp": "12:01"},
    ]
    txt = format_transcript_text(messages, language="English", model="gemini-2.5-flash")
    md = format_transcript_markdown(messages, language="English", model="gemini-2.5-flash")
    raw_json = format_transcript_json(messages, language="English", model="gemini-2.5-flash")

    assert "How much water should I drink daily?" in txt
    assert "# HealthBot AI" in md
    parsed = json.loads(raw_json)
    assert parsed["domain"] == "Healthcare"
    assert len(parsed["messages"]) == 2


def test_generate_healthcare_reply_requires_api_key() -> None:
    with pytest.raises(MissingAPIKeyError):
        generate_healthcare_reply(api_key="", history=[], user_text="Hello")


def test_generate_healthcare_reply_text_and_history() -> None:
    mock_client = MagicMock()
    mock_client.models.generate_content.return_value = SimpleNamespace(
        text="Drink warm fluids and monitor your fever."
    )

    history = [
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": "Hello! How can I help with your health today?"},
    ]
    reply = generate_healthcare_reply(
        api_key="test-key",
        history=history,
        user_text="I have a mild fever.",
        language="Spanish (Español)",
        client=mock_client,
    )
    assert "Drink warm fluids" in reply
    call_kwargs = mock_client.models.generate_content.call_args.kwargs
    assert len(call_kwargs["contents"]) == 3
    assert "Spanish" in call_kwargs["config"].system_instruction


def test_generate_healthcare_reply_voice_audio() -> None:
    mock_client = MagicMock()
    mock_client.models.generate_content.return_value = SimpleNamespace(
        text='Heard: "My ankle is swollen"\nRest, elevate, and apply a cold compress.'
    )

    reply = generate_healthcare_reply(
        api_key="test-key",
        history=[],
        audio_bytes=b"RIFF....WAVE",
        audio_mime_type="audio/wav",
        client=mock_client,
    )
    assert "ankle is swollen" in reply
    sent_contents = mock_client.models.generate_content.call_args.kwargs["contents"]
    assert len(sent_contents[0].parts) == 2


def test_generate_healthcare_reply_empty_response_raises() -> None:
    mock_client = MagicMock()
    mock_client.models.generate_content.return_value = SimpleNamespace(text="   ")
    with pytest.raises(GeminiServiceError):
        generate_healthcare_reply(
            api_key="test-key",
            history=[],
            user_text="Explain dehydration symptoms",
            client=mock_client,
        )


def test_streamlit_app_renders_cleanly() -> None:
    from streamlit.testing.v1 import AppTest

    app_path = Path(__file__).resolve().parent.parent / "app.py"
    at = AppTest.from_file(str(app_path), default_timeout=10)
    at.run()
    assert not at.exception
    assert any("HealthBot AI" in t.value for t in at.title)
    assert len(at.sidebar.selectbox) == 2


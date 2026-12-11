"""Unit and UI tests for HealthBot AI."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from healthcare_bot.config import DEFAULT_MODEL, build_system_instruction
from healthcare_bot.domain_guard import is_obviously_out_of_domain
from healthcare_bot.gemini_client import (
    GeminiServiceError,
    MissingAPIKeyError,
    detect_key_mode,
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
    assert "STRICT DOMAIN LOCK" in prompt
    assert "healthcare" in prompt.lower()
    assert "Hindi" in prompt


def test_detect_key_mode() -> None:
    assert detect_key_mode("AQ.Ab8RN6test") == "Gemini / Express Key (AQ)"
    assert detect_key_mode("AIzaSyTestKey") == "Google AI Studio (AIza)"
    assert detect_key_mode("") == "Not configured"


@pytest.mark.parametrize(
    "prompt",
    [
        "Write a Python binary search program",
        "Solve 25 * 48 + 10",
        "25 * 48",
        "Who won the IPL cricket match yesterday?",
        "What is the capital of France?",
        "Tell me a joke about cars",
    ],
)
def test_out_of_domain_prompts_blocked(prompt: str) -> None:
    assert is_obviously_out_of_domain(prompt) is True


@pytest.mark.parametrize(
    "prompt",
    [
        "I have a mild fever and cough since yesterday",
        "What is the first aid for a minor kitchen burn?",
        "How much sleep does an adult need?",
        "Can you explain my hemoglobin lab report?",
    ],
)
def test_healthcare_prompts_allowed(prompt: str) -> None:
    assert is_obviously_out_of_domain(prompt) is False


def test_short_followup_allowed_with_history() -> None:
    history = [{"role": "user", "content": "I have a headache"}]
    assert is_obviously_out_of_domain("For 2 days", history=history) is False


def test_session_persistence_roundtrip(tmp_path: Path) -> None:
    sid = create_session_id()
    messages = [
        {
            "role": "user",
            "content": "What helps a mild sore throat?",
            "timestamp": "10:00",
        },
        {
            "role": "assistant",
            "content": "Stay hydrated and rest.",
            "timestamp": "10:01",
        },
    ]
    saved_path = save_session(
        session_id=sid,
        messages=messages,
        language="English",
        model=DEFAULT_MODEL,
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
        {
            "role": "user",
            "content": "How much water should I drink daily?",
            "timestamp": "12:00",
        },
        {
            "role": "assistant",
            "content": "Fluid needs vary by activity and climate.",
            "timestamp": "12:01",
        },
    ]
    txt = format_transcript_text(messages, language="English", model=DEFAULT_MODEL)
    md = format_transcript_markdown(messages, language="English", model=DEFAULT_MODEL)
    raw_json = format_transcript_json(messages, language="English", model=DEFAULT_MODEL)

    assert "How much water should I drink daily?" in txt
    assert "# HealthBot AI" in md
    parsed = json.loads(raw_json)
    assert parsed["domain"] == "Healthcare"
    assert len(parsed["messages"]) == 2


def test_generate_healthcare_reply_requires_api_key() -> None:
    with pytest.raises(MissingAPIKeyError):
        generate_healthcare_reply(api_key="", history=[], user_text="I have a fever")


def test_generate_healthcare_reply_refuses_out_of_domain_without_api_call() -> None:
    mock_client = MagicMock()
    reply = generate_healthcare_reply(
        api_key="",
        history=[],
        user_text="Write a python sorting script",
        client=mock_client,
    )
    assert "only answer questions related to" in reply.lower()
    mock_client.models.generate_content.assert_not_called()


def test_generate_healthcare_reply_text_and_history() -> None:
    mock_client = MagicMock()
    mock_client.models.generate_content.return_value = SimpleNamespace(
        text="Drink warm fluids and monitor your fever."
    )

    history = [
        {"role": "user", "content": "Hi, I feel unwell"},
        {"role": "assistant", "content": "Hello! What symptoms are you experiencing?"},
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


def test_generate_healthcare_reply_falls_back_on_404_model() -> None:
    mock_client = MagicMock()
    mock_client.models.generate_content.side_effect = [
        RuntimeError("404 NOT_FOUND: model no longer available"),
        SimpleNamespace(text="Fallback response from gemini-3.5-flash-lite."),
    ]
    reply = generate_healthcare_reply(
        api_key="test-key",
        history=[],
        user_text="How can I manage a mild sore throat?",
        model="gemini-2.5-flash",
        client=mock_client,
    )
    assert "Fallback response" in reply
    assert mock_client.models.generate_content.call_count == 2
    second_call = mock_client.models.generate_content.call_args_list[1].kwargs
    assert second_call["model"] == DEFAULT_MODEL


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


def test_streamlit_app_renders_errors_and_multiturn_input(tmp_path: Path) -> None:
    from streamlit.testing.v1 import AppTest

    app_path = Path(__file__).resolve().parent.parent / "app.py"
    with (
        patch("healthcare_bot.history_store.DEFAULT_HISTORY_DIR", tmp_path),
        patch.dict("os.environ", {"GEMINI_API_KEY": ""}, clear=False),
    ):
        at = AppTest.from_file(str(app_path), default_timeout=10)
        at.run()
        assert not at.exception
        assert any("Clinical Triage & Wellness Console" in m.value for m in at.markdown)
        assert len(at.sidebar.selectbox) == 2

        # Error renders immediately when no API key is configured for a healthcare prompt
        at.chat_input[0].set_value("I have a headache").run()
        assert len(at.error) == 1
        assert "API key" in at.error[0].value
        # Out-of-domain question is declined cleanly and does not break subsequent input
        at.chat_input[0].set_value("Write a Python script to reverse a list").run()
        assert not at.error
        assert len(at.session_state["messages"]) == 2
        assert (
            "dedicated healthcare assistant"
            in at.session_state["messages"][1]["content"]
        )

        # Subsequent healthcare turn works cleanly when Gemini responds
        with patch(
            "healthcare_bot.gemini_client.generate_healthcare_reply",
            return_value="Rest in a quiet room and stay hydrated.",
        ):
            at.chat_input[0].set_value("What helps a mild migraine?").run()
            assert len(at.session_state["messages"]) == 4
            assert len(at.chat_message) == 4

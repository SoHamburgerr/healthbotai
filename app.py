"""Streamlit web application for HealthBot AI (Healthcare Domain Chatbot)."""

from __future__ import annotations

import hashlib
import os
from datetime import datetime
from typing import Any

import streamlit as st
from dotenv import load_dotenv

from healthcare_bot.config import (
    AVAILABLE_MODELS,
    DEFAULT_MODEL,
    QUICK_PROMPTS,
    SUPPORTED_LANGUAGES,
)
from healthcare_bot.gemini_client import (
    GeminiServiceError,
    MissingAPIKeyError,
    generate_healthcare_reply,
)
from healthcare_bot.history_store import (
    create_session_id,
    delete_session,
    format_transcript_json,
    format_transcript_markdown,
    format_transcript_text,
    list_sessions,
    load_session,
    save_session,
)

load_dotenv()


def _resolve_default_api_key() -> str:
    """Read Gemini API key from environment or optional Streamlit secrets."""
    env_key = os.getenv("GEMINI_API_KEY", "").strip()
    if env_key:
        return env_key
    try:
        return str(st.secrets.get("GEMINI_API_KEY", "")).strip()
    except Exception:
        return ""


def _init_session_state() -> None:
    """Initialize required Streamlit session state keys."""
    if "session_id" not in st.session_state:
        st.session_state.session_id = create_session_id()
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "language" not in st.session_state:
        st.session_state.language = "English"
    if "model" not in st.session_state:
        st.session_state.model = DEFAULT_MODEL
    if "api_key" not in st.session_state:
        st.session_state.api_key = _resolve_default_api_key()
    if "last_audio_hash" not in st.session_state:
        st.session_state.last_audio_hash = ""
    if "pending_prompt" not in st.session_state:
        st.session_state.pending_prompt = None


def _inject_custom_styles() -> None:
    """Apply clean medical-themed styling to the Streamlit interface."""
    st.markdown(
        """
        <style>
        .disclaimer-box {
            background-color: #eef7f6;
            border-left: 4px solid #0d9488;
            padding: 0.75rem 1rem;
            border-radius: 0.4rem;
            font-size: 0.9rem;
            color: #134e4a;
            margin-bottom: 1rem;
        }
        .emergency-box {
            background-color: #fef2f2;
            border-left: 4px solid #dc2626;
            padding: 0.65rem 0.85rem;
            border-radius: 0.4rem;
            font-size: 0.84rem;
            color: #7f1d1d;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _start_new_chat() -> None:
    """Reset active conversation to a fresh session without deleting saved logs."""
    st.session_state.session_id = create_session_id()
    st.session_state.messages = []
    st.session_state.pending_prompt = None


def _clear_current_chat() -> None:
    """Clear current messages and remove the active saved session file."""
    delete_session(st.session_state.session_id)
    st.session_state.messages = []
    st.session_state.pending_prompt = None


def _load_saved_chat(session_id: str) -> None:
    """Load an existing conversation from disk into active session state."""
    data = load_session(session_id)
    if not data:
        return
    st.session_state.session_id = data["session_id"]
    st.session_state.messages = data.get("messages", [])
    saved_lang = data.get("language")
    if saved_lang in SUPPORTED_LANGUAGES:
        st.session_state.language = saved_lang
    saved_model = data.get("model")
    if saved_model in AVAILABLE_MODELS:
        st.session_state.model = saved_model


def _handle_turn(
    user_display_text: str,
    user_text: str | None = None,
    audio_bytes: bytes | None = None,
    audio_mime_type: str = "audio/wav",
) -> None:
    """Process one user turn (text or voice), call Gemini, and persist history."""
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M")
    prior_history: list[dict[str, Any]] = list(st.session_state.messages)

    user_entry: dict[str, Any] = {
        "role": "user",
        "content": user_display_text,
        "timestamp": timestamp,
        "input_mode": "voice" if audio_bytes else "text",
    }
    st.session_state.messages.append(user_entry)

    with st.chat_message("user", avatar="👤"):
        st.markdown(user_display_text)

    with st.chat_message("assistant", avatar="🩺"):
        with st.spinner("HealthBot AI is analyzing your question..."):
            try:
                reply = generate_healthcare_reply(
                    api_key=st.session_state.api_key,
                    history=prior_history,
                    user_text=user_text,
                    audio_bytes=audio_bytes,
                    audio_mime_type=audio_mime_type,
                    language=st.session_state.language,
                    model=st.session_state.model,
                )
            except MissingAPIKeyError as exc:
                st.session_state.messages.pop()
                st.warning(str(exc))
                return
            except GeminiServiceError as exc:
                st.session_state.messages.pop()
                st.error(str(exc))
                return

        st.markdown(reply)

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": reply,
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M"),
        }
    )
    save_session(
        session_id=st.session_state.session_id,
        messages=st.session_state.messages,
        language=st.session_state.language,
        model=st.session_state.model,
    )


def _render_sidebar() -> None:
    """Render configuration, multilingual selector, history, and export controls."""
    with st.sidebar:
        st.header("🩺 HealthBot Settings")

        api_input = st.text_input(
            "Gemini API Key",
            value=st.session_state.api_key,
            type="password",
            help="Stored only in your current browser session or local .env file.",
            placeholder="AIza...",
        )
        st.session_state.api_key = api_input.strip()

        model_idx = (
            AVAILABLE_MODELS.index(st.session_state.model)
            if st.session_state.model in AVAILABLE_MODELS
            else 0
        )
        st.session_state.model = st.selectbox(
            "Gemini Model",
            options=AVAILABLE_MODELS,
            index=model_idx,
        )

        lang_options = list(SUPPORTED_LANGUAGES.keys())
        lang_idx = (
            lang_options.index(st.session_state.language)
            if st.session_state.language in lang_options
            else 0
        )
        st.session_state.language = st.selectbox(
            "Response Language (Multilingual)",
            options=lang_options,
            index=lang_idx,
        )

        st.divider()
        col_new, col_clear = st.columns(2)
        with col_new:
            if st.button("➕ New Chat", use_container_width=True):
                _start_new_chat()
                st.rerun()
        with col_clear:
            if st.button(
                "🗑️ Clear Chat",
                use_container_width=True,
                disabled=not st.session_state.messages,
            ):
                _clear_current_chat()
                st.rerun()

        st.subheader("📥 Download Conversation")
        messages = st.session_state.messages
        if messages:
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            st.download_button(
                "Download Transcript (.txt)",
                data=format_transcript_text(
                    messages, st.session_state.language, st.session_state.model
                ),
                file_name=f"healthbot_transcript_{stamp}.txt",
                mime="text/plain",
                use_container_width=True,
            )
            st.download_button(
                "Download Transcript (.md)",
                data=format_transcript_markdown(
                    messages, st.session_state.language, st.session_state.model
                ),
                file_name=f"healthbot_transcript_{stamp}.md",
                mime="text/markdown",
                use_container_width=True,
            )
            st.download_button(
                "Download Transcript (.json)",
                data=format_transcript_json(
                    messages, st.session_state.language, st.session_state.model
                ),
                file_name=f"healthbot_transcript_{stamp}.json",
                mime="application/json",
                use_container_width=True,
            )
        else:
            st.caption("Start a conversation to enable transcript downloads.")

        st.divider()
        st.subheader("🕘 Chat History")
        saved_sessions = list_sessions()
        if not saved_sessions:
            st.caption("No saved consultations yet.")
        else:
            for item in saved_sessions[:12]:
                is_current = item["session_id"] == st.session_state.session_id
                prefix = "🟢 " if is_current else "💬 "
                col_load, col_del = st.columns([5, 1])
                with col_load:
                    if st.button(
                        f"{prefix}{item['title']}",
                        key=f"load_{item['session_id']}",
                        use_container_width=True,
                        help=f"{item['message_count']} messages · {item['language']}",
                    ):
                        _load_saved_chat(item["session_id"])
                        st.rerun()
                with col_del:
                    if st.button(
                        "✖",
                        key=f"del_{item['session_id']}",
                        help="Delete saved conversation",
                    ):
                        delete_session(item["session_id"])
                        if is_current:
                            _start_new_chat()
                        st.rerun()

        st.divider()
        st.markdown(
            """
            <div class="emergency-box">
            <strong>Emergency Notice:</strong> If you experience chest pain,
            trouble breathing, severe bleeding, or sudden neurological symptoms,
            call local emergency services immediately (<strong>112 / 108</strong> in India,
            <strong>911</strong> in the US).
            </div>
            """,
            unsafe_allow_html=True,
        )


def main() -> None:
    """Run the HealthBot AI Streamlit application."""
    st.set_page_config(
        page_title="HealthBot AI — Healthcare Assistant",
        page_icon="🩺",
        layout="wide",
    )
    _init_session_state()
    _inject_custom_styles()
    _render_sidebar()

    st.title("🩺 HealthBot AI — Virtual Healthcare Assistant")
    st.caption(
        "Powered by Google Gemini API · Domain-specific Healthcare · Voice Input · Multilingual · Persistent History"
    )
    st.markdown(
        """
        <div class="disclaimer-box">
        <strong>Medical Disclaimer:</strong> HealthBot AI provides general healthcare and wellness
        information for educational purposes only. It does <strong>not</strong> replace professional
        medical diagnosis, advice, or treatment.
        </div>
        """,
        unsafe_allow_html=True,
    )

    if not st.session_state.api_key:
        st.info(
            "Enter your **Gemini API Key** in the left sidebar (or add `GEMINI_API_KEY=...` in `.env`) to start chatting."
        )

    if not st.session_state.messages:
        st.markdown("#### Quick Healthcare Questions")
        cols = st.columns(2)
        for idx, (label, prompt_text) in enumerate(QUICK_PROMPTS):
            with cols[idx % 2]:
                if st.button(f"💡 {label}", use_container_width=True):
                    st.session_state.pending_prompt = prompt_text
                    st.rerun()

    for msg in st.session_state.messages:
        avatar = "👤" if msg["role"] == "user" else "🩺"
        with st.chat_message(msg["role"], avatar=avatar):
            st.markdown(msg["content"])
            if msg.get("timestamp"):
                st.caption(msg["timestamp"])

    with st.expander("🎙️ Voice-Based Interaction (Speak Your Health Question)", expanded=False):
        audio_value = st.audio_input(
            "Record your healthcare question and HealthBot AI will listen and respond",
            key=f"voice_{st.session_state.session_id}",
        )
        if audio_value is not None:
            audio_bytes = audio_value.getvalue()
            audio_hash = hashlib.sha256(audio_bytes).hexdigest()
            if audio_bytes and audio_hash != st.session_state.last_audio_hash:
                st.session_state.last_audio_hash = audio_hash
                mime_type = getattr(audio_value, "type", None) or "audio/wav"
                _handle_turn(
                    user_display_text="🎙️ *(Voice healthcare query sent)*",
                    audio_bytes=audio_bytes,
                    audio_mime_type=mime_type,
                )
                st.rerun()

    if st.session_state.pending_prompt:
        queued = st.session_state.pending_prompt
        st.session_state.pending_prompt = None
        _handle_turn(user_display_text=queued, user_text=queued)
        st.rerun()

    user_prompt = st.chat_input(
        f"Ask a healthcare question ({st.session_state.language})..."
    )
    if user_prompt and user_prompt.strip():
        cleaned_prompt = user_prompt.strip()
        _handle_turn(user_display_text=cleaned_prompt, user_text=cleaned_prompt)
        st.rerun()


if __name__ == "__main__":
    main()

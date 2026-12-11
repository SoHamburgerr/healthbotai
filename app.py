"""Streamlit web application for HealthBot AI (Clinical Slate UI)."""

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
    detect_key_mode,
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

CARD_CATEGORIES = [
    ("Symptoms & Triage", "🌡️"),
    ("Sleep & Wellness", "🌙"),
    ("First Aid Care", "🩹"),
    ("Nutrition & Hydration", "🥗"),
]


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
    if "last_error" not in st.session_state:
        st.session_state.last_error = None


def _inject_custom_styles() -> None:
    """Apply a distinct Midnight Clinical Slate & Mint-Teal visual theme."""
    st.markdown(
        """
        <style>
        .stApp {
            background: radial-gradient(circle at top right, #13253d 0%, #0b1320 55%, #070d17 100%);
        }
        .hero-card {
            background: linear-gradient(135deg, rgba(17, 34, 56, 0.96), rgba(13, 59, 62, 0.78));
            border: 1px solid rgba(45, 212, 191, 0.28);
            border-radius: 16px;
            padding: 1.25rem 1.5rem;
            margin-bottom: 1rem;
            box-shadow: 0 10px 30px rgba(0, 0, 0, 0.28);
        }
        .hero-title {
            font-size: 1.7rem;
            font-weight: 700;
            color: #f0fdfa;
            margin: 0 0 0.35rem 0;
            letter-spacing: -0.02em;
        }
        .hero-subtitle {
            color: #cbd5e1;
            font-size: 0.94rem;
            margin: 0 0 0.85rem 0;
        }
        .pill-row {
            display: flex;
            flex-wrap: wrap;
            gap: 0.5rem;
        }
        .status-pill {
            background: rgba(15, 23, 42, 0.75);
            border: 1px solid rgba(45, 212, 191, 0.35);
            color: #5eead4;
            border-radius: 999px;
            padding: 0.22rem 0.75rem;
            font-size: 0.78rem;
            font-weight: 600;
        }
        .safety-strip {
            display: flex;
            flex-wrap: wrap;
            justify-content: space-between;
            gap: 0.75rem;
            background: rgba(17, 28, 46, 0.85);
            border: 1px solid rgba(148, 163, 184, 0.2);
            border-left: 4px solid #2dd4bf;
            border-radius: 10px;
            padding: 0.65rem 1rem;
            margin-bottom: 1rem;
            font-size: 0.84rem;
            color: #cbd5e1;
        }
        .emergency-pill {
            color: #fca5a5;
            font-weight: 600;
        }
        .triage-card {
            background: rgba(17, 28, 46, 0.9);
            border: 1px solid rgba(45, 212, 191, 0.2);
            border-radius: 12px;
            padding: 0.85rem 1rem 0.4rem 1rem;
            margin-bottom: 0.35rem;
        }
        .triage-tag {
            color: #2dd4bf;
            font-size: 0.72rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.06em;
        }
        .triage-desc {
            color: #94a3b8;
            font-size: 0.83rem;
            margin-top: 0.25rem;
        }
        div[data-testid="stChatMessage"] {
            background: rgba(17, 28, 46, 0.72);
            border: 1px solid rgba(148, 163, 184, 0.14);
            border-radius: 14px;
            padding: 0.75rem 1rem;
            margin-bottom: 0.6rem;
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
    st.session_state.last_error = None


def _clear_current_chat() -> None:
    """Clear current messages and remove the active saved session file."""
    delete_session(st.session_state.session_id)
    st.session_state.messages = []
    st.session_state.pending_prompt = None
    st.session_state.last_error = None


def _load_saved_chat(session_id: str) -> None:
    """Load an existing conversation from disk into active session state."""
    data = load_session(session_id)
    if not data:
        return
    st.session_state.session_id = data["session_id"]
    st.session_state.messages = data.get("messages", [])
    st.session_state.last_error = None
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
) -> bool:
    """Process one user turn (text or voice), call Gemini, and persist history."""
    st.session_state.last_error = None
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M")
    prior_history: list[dict[str, Any]] = list(st.session_state.messages)

    user_entry: dict[str, Any] = {
        "role": "user",
        "content": user_display_text,
        "timestamp": timestamp,
        "input_mode": "voice" if audio_bytes else "text",
    }
    st.session_state.messages.append(user_entry)

    with st.chat_message("user", avatar="🧑‍⚕️"):
        st.markdown(user_display_text)

    with st.chat_message("assistant", avatar="🩺"):
        with st.spinner("HealthBot AI is reviewing your healthcare query..."):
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
            except (MissingAPIKeyError, GeminiServiceError) as exc:
                st.session_state.messages.pop()
                st.error(str(exc))
                return False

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
    return True


def _render_sidebar() -> None:
    """Render clinical console controls, exports, and saved consultations."""
    with st.sidebar:
        st.markdown("### 🏥 Clinical Console")

        st.text_input(
            "Gemini API Key",
            key="api_key",
            type="password",
            help="Supports AI Studio (AIza...) and Gemini / Express (AQ....) keys.",
            placeholder="AIza... or AQ....",
        )
        key_mode = detect_key_mode(st.session_state.api_key)
        st.caption(f"Auth Mode: **{key_mode}**")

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
            "Consultation Language",
            options=lang_options,
            index=lang_idx,
        )

        st.divider()
        st.markdown("#### Session Actions")
        col_new, col_clear = st.columns(2)
        with col_new:
            if st.button("➕ New", use_container_width=True):
                _start_new_chat()
                st.rerun()
        with col_clear:
            if st.button(
                "🗑️ Clear",
                use_container_width=True,
                disabled=not st.session_state.messages,
            ):
                _clear_current_chat()
                st.rerun()

        with st.expander("📥 Export Transcript", expanded=False):
            messages = st.session_state.messages
            if messages:
                stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                st.download_button(
                    "Export Plain Text (.txt)",
                    data=format_transcript_text(
                        messages, st.session_state.language, st.session_state.model
                    ),
                    file_name=f"healthbot_transcript_{stamp}.txt",
                    mime="text/plain",
                    use_container_width=True,
                )
                st.download_button(
                    "Export Markdown (.md)",
                    data=format_transcript_markdown(
                        messages, st.session_state.language, st.session_state.model
                    ),
                    file_name=f"healthbot_transcript_{stamp}.md",
                    mime="text/markdown",
                    use_container_width=True,
                )
                st.download_button(
                    "Export JSON (.json)",
                    data=format_transcript_json(
                        messages, st.session_state.language, st.session_state.model
                    ),
                    file_name=f"healthbot_transcript_{stamp}.json",
                    mime="application/json",
                    use_container_width=True,
                )
            else:
                st.caption("Ask a healthcare question to enable exports.")

        st.divider()
        st.markdown("#### 🗂️ Saved Consultations")
        saved_sessions = list_sessions()
        if not saved_sessions:
            st.caption("No saved consultations yet.")
        else:
            for item in saved_sessions[:12]:
                is_current = item["session_id"] == st.session_state.session_id
                prefix = "● " if is_current else "○ "
                col_load, col_del = st.columns([5, 1])
                with col_load:
                    if st.button(
                        f"{prefix}{item['title']}",
                        key=f"load_{item['session_id']}",
                        use_container_width=True,
                        help=f"{item['message_count']} msgs · {item['language']}",
                    ):
                        _load_saved_chat(item["session_id"])
                        st.rerun()
                with col_del:
                    if st.button(
                        "✖",
                        key=f"del_{item['session_id']}",
                        help="Delete saved consultation",
                    ):
                        delete_session(item["session_id"])
                        if is_current:
                            _start_new_chat()
                        st.rerun()


def _render_hero_and_safety() -> None:
    """Render the clinical header banner and safety strip."""
    key_mode = detect_key_mode(st.session_state.api_key)
    msg_count = len(st.session_state.messages)
    st.markdown(
        f"""
        <div class="hero-card">
            <div class="hero-title">🩺 HealthBot AI · Clinical Triage & Wellness Console</div>
            <div class="hero-subtitle">
                Dedicated strictly to healthcare, symptoms awareness, first aid, nutrition, and wellness guidance.
                Non-healthcare questions are automatically declined.
            </div>
            <div class="pill-row">
                <span class="status-pill">Domain Lock: Healthcare Only</span>
                <span class="status-pill">Model: {st.session_state.model}</span>
                <span class="status-pill">Language: {st.session_state.language}</span>
                <span class="status-pill">Auth: {key_mode}</span>
                <span class="status-pill">Messages: {msg_count}</span>
            </div>
        </div>
        <div class="safety-strip">
            <span><strong>Educational Guidance Only:</strong> Not a substitute for a licensed physician or medical diagnosis.</span>
            <span class="emergency-pill">Emergency: Call 112 / 108 (India) or 911 (US)</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_triage_starter_grid() -> None:
    """Render a 2x2 starter card grid when the consultation is empty."""
    st.markdown("#### Choose a Healthcare Topic or Ask Below")
    cols = st.columns(2)
    for idx, (label, prompt_text) in enumerate(QUICK_PROMPTS):
        category, icon = CARD_CATEGORIES[idx % len(CARD_CATEGORIES)]
        with cols[idx % 2]:
            st.markdown(
                f"""
                <div class="triage-card">
                    <div class="triage-tag">{icon} {category}</div>
                    <div class="triage-desc">{prompt_text}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            if st.button(
                f"Ask about {label}",
                key=f"quick_{idx}",
                use_container_width=True,
            ):
                st.session_state.pending_prompt = prompt_text
                st.rerun()


def main() -> None:
    """Run the HealthBot AI Streamlit application."""
    st.set_page_config(
        page_title="HealthBot AI — Clinical Console",
        page_icon="🩺",
        layout="wide",
    )
    _init_session_state()
    _inject_custom_styles()
    _render_sidebar()
    _render_hero_and_safety()

    if not st.session_state.api_key.strip():
        st.info(
            "Enter your **Gemini API Key** (`AIza...` or `AQ....`) in the left sidebar or `.env` to begin."
        )

    if not st.session_state.messages:
        _render_triage_starter_grid()

    for msg in st.session_state.messages:
        avatar = "🧑‍⚕️" if msg["role"] == "user" else "🩺"
        with st.chat_message(msg["role"], avatar=avatar):
            st.markdown(msg["content"])
            if msg.get("timestamp"):
                mode = msg.get("input_mode", "")
                badge = " · Voice" if mode == "voice" else ""
                st.caption(f"{msg['timestamp']}{badge}")

    with st.expander("🎙️ Voice Consultation Input (Click to Record)", expanded=False):
        audio_value = st.audio_input(
            "Speak your healthcare question clearly",
            key=f"voice_{st.session_state.session_id}",
        )
        if audio_value is not None:
            audio_bytes = audio_value.getvalue()
            audio_hash = hashlib.sha256(audio_bytes).hexdigest()
            if audio_bytes and audio_hash != st.session_state.last_audio_hash:
                st.session_state.last_audio_hash = audio_hash
                mime_type = getattr(audio_value, "type", None) or "audio/wav"
                if _handle_turn(
                    user_display_text="🎙️ *(Voice healthcare query sent)*",
                    audio_bytes=audio_bytes,
                    audio_mime_type=mime_type,
                ):
                    st.rerun()

    if st.session_state.pending_prompt:
        queued = st.session_state.pending_prompt
        st.session_state.pending_prompt = None
        if _handle_turn(user_display_text=queued, user_text=queued):
            st.rerun()

    user_prompt = st.chat_input(
        f"Ask a healthcare question ({st.session_state.language})..."
    )
    if user_prompt and user_prompt.strip():
        cleaned_prompt = user_prompt.strip()
        if _handle_turn(user_display_text=cleaned_prompt, user_text=cleaned_prompt):
            st.rerun()


if __name__ == "__main__":
    main()

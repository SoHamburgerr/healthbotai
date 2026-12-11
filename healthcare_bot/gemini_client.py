"""Google Gemini API client wrapper for text and voice healthcare queries."""

from __future__ import annotations

from typing import Any

from google import genai
from google.genai import types

from healthcare_bot.config import DEFAULT_MODEL, build_system_instruction


class MissingAPIKeyError(ValueError):
    """Raised when the Gemini API key is missing or empty."""


class GeminiServiceError(RuntimeError):
    """Raised when the Gemini API request fails or returns an empty response."""


def _build_conversation_contents(
    history: list[dict[str, Any]],
    user_text: str | None = None,
    audio_bytes: bytes | None = None,
    audio_mime_type: str = "audio/wav",
) -> list[types.Content]:
    """Convert stored chat messages and current input into Gemini Content objects."""
    contents: list[types.Content] = []
    for msg in history:
        role = "model" if msg.get("role") == "assistant" else "user"
        text = str(msg.get("content", "")).strip()
        if text:
            contents.append(
                types.Content(
                    role=role,
                    parts=[types.Part.from_text(text=text)],
                )
            )

    current_parts: list[types.Part] = []
    if audio_bytes:
        current_parts.append(
            types.Part.from_bytes(data=audio_bytes, mime_type=audio_mime_type)
        )
        prompt_text = (
            user_text.strip()
            if user_text and user_text.strip()
            else (
                "Listen carefully to the user's spoken healthcare question in the audio. "
                "First include a short line 'Heard: \"<brief transcript>\"', then provide "
                "your clear, helpful healthcare guidance."
            )
        )
        current_parts.append(types.Part.from_text(text=prompt_text))
    elif user_text and user_text.strip():
        current_parts.append(types.Part.from_text(text=user_text.strip()))
    else:
        raise ValueError("Either user_text or audio_bytes must be provided.")

    contents.append(types.Content(role="user", parts=current_parts))
    return contents


def generate_healthcare_reply(
    api_key: str,
    history: list[dict[str, Any]],
    user_text: str | None = None,
    audio_bytes: bytes | None = None,
    audio_mime_type: str = "audio/wav",
    language: str = "English",
    model: str = DEFAULT_MODEL,
    client: genai.Client | None = None,
) -> str:
    """Send conversation history and user text/voice input to Gemini and return reply text."""
    cleaned_key = (api_key or "").strip()
    if not cleaned_key and client is None:
        raise MissingAPIKeyError(
            "Gemini API key is required. Add GEMINI_API_KEY to .env or enter it in the sidebar."
        )

    active_client = client or genai.Client(api_key=cleaned_key)
    contents = _build_conversation_contents(
        history=history,
        user_text=user_text,
        audio_bytes=audio_bytes,
        audio_mime_type=audio_mime_type,
    )
    config = types.GenerateContentConfig(
        system_instruction=build_system_instruction(language),
        temperature=0.4,
        max_output_tokens=1500,
    )

    try:
        response = active_client.models.generate_content(
            model=model,
            contents=contents,
            config=config,
        )
    except Exception as exc:
        raise GeminiServiceError(f"Gemini API error: {exc}") from exc

    reply_text = getattr(response, "text", None)
    if not reply_text or not reply_text.strip():
        raise GeminiServiceError(
            "Gemini returned an empty response. Please rephrase your healthcare question."
        )
    return reply_text.strip()

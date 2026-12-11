"""Google Gemini API client wrapper for text and voice healthcare queries."""

from __future__ import annotations

from typing import Any

from google import genai
from google.genai import types

from healthcare_bot.config import DEFAULT_MODEL, build_system_instruction
from healthcare_bot.domain_guard import (
    build_refusal_message,
    is_obviously_out_of_domain,
)


class MissingAPIKeyError(ValueError):
    """Raised when the Gemini API key is missing or empty."""


class GeminiServiceError(RuntimeError):
    """Raised when the Gemini API request fails or returns an empty response."""


def detect_key_mode(api_key: str) -> str:
    """Identify the API key format label for display."""
    cleaned = (api_key or "").strip()
    if cleaned.startswith("AQ."):
        return "Google AI Studio (AQ)"
    if cleaned:
        return "Google AI Studio (AIza)"
    return "Not configured"


def create_genai_client(api_key: str) -> genai.Client:
    """Create a Google Gen AI client targeting the Gemini Developer API."""
    cleaned = api_key.strip().strip('"').strip("'")
    return genai.Client(api_key=cleaned, vertexai=False)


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
                "Listen carefully to the user's spoken question in the audio. "
                "First include a short line 'Heard: \"<brief transcript>\"'. "
                "If the question is outside healthcare, medicine, wellness, nutrition, "
                "mental health, or first aid, refuse politely without answering it. "
                "Otherwise provide clear, helpful healthcare guidance."
            )
        )
        current_parts.append(types.Part.from_text(text=prompt_text))
    elif user_text and user_text.strip():
        current_parts.append(types.Part.from_text(text=user_text.strip()))
    else:
        raise ValueError("Either user_text or audio_bytes must be provided.")

    contents.append(types.Content(role="user", parts=current_parts))
    return contents


def _call_model_with_fallback(
    active_client: genai.Client,
    model: str,
    contents: list[types.Content],
    config: types.GenerateContentConfig,
) -> Any:
    """Invoke generate_content and fall back to DEFAULT_MODEL on retired 404 models."""
    try:
        return active_client.models.generate_content(
            model=model,
            contents=contents,
            config=config,
        )
    except Exception as exc:
        err_text = str(exc)
        if "404" in err_text and "NOT_FOUND" in err_text and model != DEFAULT_MODEL:
            return active_client.models.generate_content(
                model=DEFAULT_MODEL,
                contents=contents,
                config=config,
            )
        raise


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
    """Enforce healthcare domain lock, call Gemini, and return the response text."""
    if not audio_bytes and is_obviously_out_of_domain(user_text, history=history):
        return build_refusal_message(language)

    cleaned_key = (api_key or "").strip().strip('"').strip("'")
    if not cleaned_key and client is None:
        raise MissingAPIKeyError(
            "Gemini API key is required. Add GEMINI_API_KEY to .env or paste it in the sidebar."
        )

    active_client = client or create_genai_client(cleaned_key)
    contents = _build_conversation_contents(
        history=history,
        user_text=user_text,
        audio_bytes=audio_bytes,
        audio_mime_type=audio_mime_type,
    )
    config = types.GenerateContentConfig(
        system_instruction=build_system_instruction(language),
        max_output_tokens=1500,
    )

    try:
        response = _call_model_with_fallback(
            active_client=active_client,
            model=model,
            contents=contents,
            config=config,
        )
    except Exception as exc:
        err_text = str(exc)
        if (
            "API_KEY_INVALID" in err_text
            or "API key not valid" in err_text
            or "401" in err_text
        ):
            raise GeminiServiceError(
                "Invalid or revoked Gemini API key. Generate a fresh key at "
                "https://aistudio.google.com/apikey and paste it into the sidebar "
                "(or .env / Streamlit Secrets) with no extra spaces."
            ) from exc
        raise GeminiServiceError(f"Gemini API error: {exc}") from exc

    reply_text = getattr(response, "text", None)
    if not reply_text or not reply_text.strip():
        raise GeminiServiceError(
            "Gemini returned an empty response. Please rephrase your healthcare question."
        )
    return reply_text.strip()

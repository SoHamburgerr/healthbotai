"""Persistent JSON chat history storage and transcript export utilities."""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

DEFAULT_HISTORY_DIR = Path("chat_history")


def _safe_session_id(session_id: str) -> str:
    """Sanitize a session identifier for safe filename creation."""
    cleaned = re.sub(r"[^a-zA-Z0-9_-]", "", session_id)
    if not cleaned:
        raise ValueError("Invalid session identifier.")
    return cleaned


def create_session_id() -> str:
    """Generate a timestamped unique session identifier."""
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    return f"chat_{stamp}_{uuid4().hex[:6]}"


def derive_session_title(messages: list[dict[str, Any]]) -> str:
    """Create a short human-readable title from the first user message."""
    for msg in messages:
        if msg.get("role") == "user":
            text = str(msg.get("content", "")).strip()
            if text:
                single_line = " ".join(text.split())
                return (
                    single_line[:42] + "..."
                    if len(single_line) > 42
                    else single_line
                )
    return "New Consultation"


def save_session(
    session_id: str,
    messages: list[dict[str, Any]],
    language: str = "English",
    model: str = "gemini-2.5-flash",
    history_dir: Path = DEFAULT_HISTORY_DIR,
) -> Path:
    """Persist a chat session and its metadata to a JSON file."""
    safe_id = _safe_session_id(session_id)
    history_dir.mkdir(parents=True, exist_ok=True)
    file_path = history_dir / f"{safe_id}.json"

    existing_created_at = None
    if file_path.exists():
        try:
            existing = json.loads(file_path.read_text(encoding="utf-8"))
            existing_created_at = existing.get("created_at")
        except (OSError, json.JSONDecodeError):
            existing_created_at = None

    now_iso = datetime.now(timezone.utc).isoformat()
    payload = {
        "session_id": safe_id,
        "title": derive_session_title(messages),
        "language": language,
        "model": model,
        "created_at": existing_created_at or now_iso,
        "updated_at": now_iso,
        "messages": messages,
    }
    file_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return file_path


def load_session(
    session_id: str, history_dir: Path = DEFAULT_HISTORY_DIR
) -> dict[str, Any] | None:
    """Load a saved chat session by ID, returning None if missing or corrupt."""
    safe_id = _safe_session_id(session_id)
    file_path = history_dir / f"{safe_id}.json"
    if not file_path.exists():
        return None
    try:
        data = json.loads(file_path.read_text(encoding="utf-8"))
        if isinstance(data, dict) and isinstance(data.get("messages"), list):
            return data
    except (OSError, json.JSONDecodeError):
        return None
    return None


def list_sessions(
    history_dir: Path = DEFAULT_HISTORY_DIR,
) -> list[dict[str, Any]]:
    """Return metadata for all saved sessions sorted from newest to oldest."""
    if not history_dir.exists():
        return []

    sessions: list[dict[str, Any]] = []
    for path in history_dir.glob("*.json"):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(data, dict):
            continue
        messages = data.get("messages", [])
        if not messages:
            continue
        sessions.append(
            {
                "session_id": data.get("session_id", path.stem),
                "title": data.get("title") or derive_session_title(messages),
                "language": data.get("language", "English"),
                "model": data.get("model", ""),
                "updated_at": data.get("updated_at", ""),
                "message_count": len(messages),
            }
        )

    sessions.sort(key=lambda item: item.get("updated_at", ""), reverse=True)
    return sessions


def delete_session(
    session_id: str, history_dir: Path = DEFAULT_HISTORY_DIR
) -> bool:
    """Delete a saved chat session file if it exists."""
    safe_id = _safe_session_id(session_id)
    file_path = history_dir / f"{safe_id}.json"
    if file_path.exists():
        file_path.unlink()
        return True
    return False


def format_transcript_text(
    messages: list[dict[str, Any]],
    language: str = "English",
    model: str = "gemini-2.5-flash",
) -> str:
    """Format conversation messages as a clean plain-text transcript."""
    lines = [
        "HealthBot AI - Healthcare Consultation Transcript",
        f"Exported: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"Language: {language} | Model: {model}",
        "=" * 60,
        "",
    ]
    for msg in messages:
        speaker = "Patient / User" if msg.get("role") == "user" else "HealthBot AI"
        timestamp = msg.get("timestamp", "")
        header = f"[{speaker}]" + (f" ({timestamp})" if timestamp else "")
        lines.append(header)
        lines.append(str(msg.get("content", "")).strip())
        lines.append("-" * 60)
    lines.append(
        "Disclaimer: For informational purposes only. Not a substitute for professional medical advice."
    )
    return "\n".join(lines)


def format_transcript_markdown(
    messages: list[dict[str, Any]],
    language: str = "English",
    model: str = "gemini-2.5-flash",
) -> str:
    """Format conversation messages as a structured Markdown document."""
    lines = [
        "# HealthBot AI — Consultation Transcript",
        "",
        f"- **Exported:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"- **Language:** {language}",
        f"- **Model:** `{model}`",
        "",
        "---",
        "",
    ]
    for msg in messages:
        speaker = "👤 User" if msg.get("role") == "user" else "🩺 HealthBot AI"
        timestamp = msg.get("timestamp", "")
        suffix = f" · _{timestamp}_" if timestamp else ""
        lines.append(f"### {speaker}{suffix}")
        lines.append("")
        lines.append(str(msg.get("content", "")).strip())
        lines.append("")
    lines.append("---")
    lines.append(
        "> **Disclaimer:** This transcript is for educational and informational purposes only and does not constitute medical diagnosis or treatment."
    )
    return "\n".join(lines)


def format_transcript_json(
    messages: list[dict[str, Any]],
    language: str = "English",
    model: str = "gemini-2.5-flash",
) -> str:
    """Serialize conversation messages and metadata as formatted JSON."""
    payload = {
        "application": "HealthBot AI",
        "domain": "Healthcare",
        "exported_at": datetime.now(timezone.utc).isoformat(),
        "language": language,
        "model": model,
        "messages": messages,
    }
    return json.dumps(payload, indent=2, ensure_ascii=False)

"""Conversation history and user preferences persisted in local JSON."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from .config import DEFAULT_TIMEZONE
from .storage import JSONStore

DEFAULT_PREFERENCES: dict[str, Any] = {
    "user_name": "",
    "show_trace": True,
    "voice_duration_seconds": 6,
    "timezone": DEFAULT_TIMEZONE,
}


class MemoryManager:
    """Stores conversation history and user preferences."""

    def __init__(
        self,
        history_path: Path,
        preferences_path: Path,
        timezone_name: str = DEFAULT_TIMEZONE,
    ) -> None:
        self.history_store = JSONStore(history_path, default_factory=list)
        self.prefs_store = JSONStore(
            preferences_path, default_factory=lambda: dict(DEFAULT_PREFERENCES)
        )
        self.tz = ZoneInfo(timezone_name)

    def add_turn(
        self,
        user_prompt: str,
        assistant_response: str,
        trace: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        history = self.history_store.load()
        entry = {
            "timestamp": datetime.now(self.tz).isoformat(),
            "user": user_prompt,
            "assistant": assistant_response,
            "trace": trace or {},
        }
        history.append(entry)
        self.history_store.save(history)
        return entry

    def get_recent_history(self, limit: int = 6) -> list[dict[str, Any]]:
        history = self.history_store.load()
        return history[-max(1, limit) :]

    def get_preferences(self) -> dict[str, Any]:
        prefs = dict(DEFAULT_PREFERENCES)
        prefs.update(self.prefs_store.load())
        return prefs

    def set_preference(self, key: str, value: Any) -> dict[str, Any]:
        if not isinstance(key, str) or not key.strip():
            return {"ok": False, "error": "Preference key cannot be empty."}
        clean_key = key.strip()
        prefs = self.get_preferences()
        prefs[clean_key] = value
        self.prefs_store.save(prefs)
        return {
            "ok": True,
            "preferences": prefs,
            "message": f"Saved preference '{clean_key}' = {value!r}.",
        }

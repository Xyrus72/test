"""Resilient atomic JSON storage with corruption recovery."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


class JSONStore:
    """Reads and writes JSON files atomically and recovers from corrupted files."""

    def __init__(self, path: Path, default_factory: Any) -> None:
        self.path = Path(path)
        self.default_factory = default_factory
        self.last_recovery_warning: str | None = None

    def load(self) -> Any:
        self.last_recovery_warning = None
        if not self.path.exists():
            return self._default()

        try:
            raw = self.path.read_text(encoding="utf-8")
            if not raw.strip():
                raise ValueError("Empty JSON file")
            data = json.loads(raw)
            expected_type = type(self._default())
            if not isinstance(data, expected_type):
                raise ValueError(
                    f"Expected {expected_type.__name__}, got {type(data).__name__}"
                )
            return data
        except (json.JSONDecodeError, ValueError, OSError) as exc:
            backup_path = self._backup_corrupted_file()
            self.last_recovery_warning = (
                f"Recovered corrupted file '{self.path.name}' ({exc}). "
                f"Backup saved to '{backup_path.name}'."
            )
            default_data = self._default()
            self.save(default_data)
            return default_data

    def save(self, data: Any) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(
            dir=str(self.path.parent),
            prefix=f".{self.path.name}.",
            suffix=".tmp",
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(data, handle, indent=2, ensure_ascii=False)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp_name, self.path)
        except Exception:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
            raise

    def _backup_corrupted_file(self) -> Path:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        backup = self.path.with_name(f"{self.path.name}.corrupt.{stamp}")
        if self.path.exists():
            shutil.copy2(self.path, backup)
        return backup

    def _default(self) -> Any:
        return self.default_factory() if callable(self.default_factory) else self.default_factory

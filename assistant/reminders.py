"""Reminder management, notifications, and restart recovery."""

from __future__ import annotations

import threading
from datetime import datetime
from pathlib import Path
from typing import Any, Callable
from zoneinfo import ZoneInfo

from .config import DEFAULT_TIMEZONE
from .datetime_utils import describe, resolve_datetime
from .storage import JSONStore
from .tasks import find_item


class ReminderManager:
    """Manages reminders with strict Python date validation and JSON persistence."""

    def __init__(
        self,
        path: Path,
        timezone_name: str = DEFAULT_TIMEZONE,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        self.store = JSONStore(path, default_factory=list)
        self.timezone_name = timezone_name
        self.tz = ZoneInfo(timezone_name)
        self._clock = clock or (lambda: datetime.now(self.tz))

    def now(self) -> datetime:
        return self._clock().astimezone(self.tz)

    def _next_id(self, reminders: list[dict[str, Any]]) -> int:
        return max((int(r.get("id", 0)) for r in reminders), default=0) + 1

    def _parse(self, when: Any) -> tuple[Any, dict[str, Any] | None]:
        parsed = resolve_datetime(when if isinstance(when, str) else None, now=self.now(), timezone_name=self.timezone_name)
        if parsed.ok:
            return parsed, None
        return None, {
            "ok": False,
            "needs_clarification": bool(parsed.needs_clarification),
            "clarify": parsed.clarify_kind,
            "error": parsed.error,
        }

    def _describe_iso(self, iso: str) -> str:
        try:
            return describe(datetime.fromisoformat(iso).astimezone(self.tz), self.now())
        except (TypeError, ValueError):
            return str(iso)

    def add_reminder(self, title: str | None = None, remind_at: str | None = None) -> dict[str, Any]:
        if not isinstance(title, str) or not title.strip():
            return {
                "ok": False,
                "needs_clarification": True,
                "clarify": "title",
                "error": "What should I remind you about?",
            }

        clean_title = " ".join(title.strip().split())
        parsed, err = self._parse(remind_at)
        if err:
            return err

        reminders = self.store.load()
        for existing in reminders:
            if (
                existing.get("status") == "pending"
                and existing.get("title", "").strip().lower() == clean_title.lower()
                and existing.get("remind_at") == parsed.iso
            ):
                return {
                    "ok": False,
                    "duplicate": True,
                    "error": (
                        f"You already have this reminder: #{existing['id']} '{existing['title']}' "
                        f"{self._describe_iso(existing['remind_at'])}. No duplicate added."
                    ),
                    "existing_reminder": existing,
                }

        reminder = {
            "id": self._next_id(reminders),
            "title": clean_title,
            "remind_at": parsed.iso,
            "status": "pending",
            "notified": False,
            "created_at": self.now().isoformat(),
            "completed_at": None,
        }
        reminders.append(reminder)
        self.store.save(reminders)
        return {
            "ok": True,
            "reminder": reminder,
            "message": f"Reminder #{reminder['id']} set: '{reminder['title']}' {describe(parsed.dt, self.now())}.",
        }

    def list_reminders(self, status: str = "all") -> dict[str, Any]:
        normalized = (status or "all").strip().lower()
        if normalized not in {"all", "pending", "completed"}:
            normalized = "all"
        reminders = self.store.load()
        if normalized != "all":
            reminders = [r for r in reminders if r.get("status") == normalized]
        reminders.sort(key=lambda r: r.get("remind_at", ""))
        return {
            "ok": True,
            "count": len(reminders),
            "reminders": reminders,
            "message": "No reminders found." if not reminders else f"Found {len(reminders)} reminder(s).",
        }

    def update_reminder(
        self,
        reminder_id: int | None = None,
        title: str | None = None,
        new_title: str | None = None,
        new_remind_at: str | None = None,
    ) -> dict[str, Any]:
        reminders = self.store.load()
        match, err = find_item(reminders, "reminder", reminder_id, title, only_pending=True)
        if err:
            return err
        assert match is not None

        if not (isinstance(new_title, str) and new_title.strip()) and not (
            isinstance(new_remind_at, str) and new_remind_at.strip()
        ):
            return {
                "ok": False,
                "needs_clarification": True,
                "clarify": "time",
                "error": f"What should I change '{match['title']}' to? Tell me a new time (e.g. '5 PM').",
            }

        if isinstance(new_remind_at, str) and new_remind_at.strip():
            parsed, perr = self._parse(new_remind_at)
            if perr:
                return perr
            match["remind_at"] = parsed.iso
            match["notified"] = False
        if isinstance(new_title, str) and new_title.strip():
            match["title"] = " ".join(new_title.strip().split())

        self.store.save(reminders)
        return {
            "ok": True,
            "reminder": match,
            "message": f"Updated reminder #{match['id']}: '{match['title']}' {self._describe_iso(match['remind_at'])}.",
        }

    def complete_reminder(self, reminder_id: int | None = None, title: str | None = None) -> dict[str, Any]:
        reminders = self.store.load()
        match, err = find_item(reminders, "reminder", reminder_id, title, only_pending=True)
        if err:
            return err
        assert match is not None
        match["status"] = "completed"
        match["completed_at"] = self.now().isoformat()
        self.store.save(reminders)
        return {"ok": True, "reminder": match, "message": f"Completed reminder #{match['id']}: {match['title']}"}

    def delete_reminder(self, reminder_id: int | None = None, title: str | None = None) -> dict[str, Any]:
        reminders = self.store.load()
        match, err = find_item(reminders, "reminder", reminder_id, title)
        if err:
            return err
        assert match is not None
        self.store.save([r for r in reminders if r["id"] != match["id"]])
        return {"ok": True, "deleted_reminder": match, "message": f"Deleted reminder #{match['id']}: {match['title']}"}

    def check_due_reminders(self) -> list[dict[str, Any]]:
        """Return and mark as notified any pending reminders that are now due."""
        reminders = self.store.load()
        current = self.now()
        due: list[dict[str, Any]] = []
        for rem in reminders:
            if rem.get("status") != "pending" or rem.get("notified"):
                continue
            try:
                scheduled = datetime.fromisoformat(rem["remind_at"]).astimezone(self.tz)
            except (KeyError, TypeError, ValueError):
                continue
            if scheduled <= current:
                rem["notified"] = True
                rem["notified_at"] = current.isoformat()
                due.append(rem)
        if due:
            self.store.save(reminders)
        return due

    def recover_pending_on_startup(self) -> dict[str, list[dict[str, Any]]]:
        """Recover pending reminders after restart: separate overdue vs upcoming."""
        overdue = self.check_due_reminders()
        upcoming = [r for r in self.store.load() if r.get("status") == "pending" and not r.get("notified")]
        upcoming.sort(key=lambda r: r.get("remind_at", ""))
        return {"overdue": overdue, "upcoming": upcoming}


class ReminderScheduler:
    """Background daemon that polls for due reminders and triggers notifications."""

    def __init__(
        self,
        manager: ReminderManager,
        on_notify: Callable[[dict[str, Any]], None],
        poll_interval_seconds: float = 15.0,
    ) -> None:
        self.manager = manager
        self.on_notify = on_notify
        self.poll_interval_seconds = poll_interval_seconds
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> dict[str, list[dict[str, Any]]]:
        recovered = self.manager.recover_pending_on_startup()
        for rem in recovered["overdue"]:
            self.on_notify(rem)
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return recovered

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=2.0)

    def _run(self) -> None:
        while not self._stop_event.wait(self.poll_interval_seconds):
            try:
                for rem in self.manager.check_due_reminders():
                    self.on_notify(rem)
            except Exception:  # never let the notifier thread die
                continue

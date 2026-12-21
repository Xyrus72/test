"""Task management with validation, duplicate detection, and JSON persistence."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from .config import DEFAULT_TIMEZONE
from .storage import JSONStore


def find_item(
    items: list[dict[str, Any]],
    kind: str,
    item_id: Any = None,
    title: Any = None,
    only_pending: bool = False,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """Find exactly one task/reminder by id or (partial) title; ask when ambiguous."""
    candidates = [i for i in items if not only_pending or i.get("status") == "pending"]

    if item_id not in (None, ""):
        try:
            iid = int(str(item_id).lstrip("#"))
        except (TypeError, ValueError):
            return None, {
                "ok": False,
                "needs_clarification": True,
                "clarify": "target",
                "error": f"Which {kind} do you mean? Tell me its number (e.g. #2) or title.",
            }
        for item in candidates:
            if item.get("id") == iid:
                return item, None
        return None, {"ok": False, "error": f"I couldn't find {kind} #{iid}. Say 'list my {kind}s' to see them."}

    if not isinstance(title, str) or not title.strip():
        return None, {
            "ok": False,
            "needs_clarification": True,
            "clarify": "target",
            "error": f"Which {kind} do you mean? Tell me its number (e.g. #2) or title.",
        }

    query = title.strip().lower()
    exact = [i for i in candidates if i.get("title", "").strip().lower() == query]
    partial = [i for i in candidates if query in i.get("title", "").strip().lower()]
    for group in (exact, partial):
        if len(group) == 1:
            return group[0], None
        if len(group) > 1:
            return None, {
                "ok": False,
                "needs_clarification": True,
                "clarify": "match",
                "error": f"Several {kind}s match. Which one do you mean? Reply with its number:",
                "matches": group,
            }
    return None, {"ok": False, "error": f"I couldn't find a {kind} matching '{title}'. Say 'list my {kind}s' to see them."}


class TaskManager:
    """Manages tasks stored in a local JSON file."""

    def __init__(self, path: Path, timezone_name: str = DEFAULT_TIMEZONE) -> None:
        self.store = JSONStore(path, default_factory=list)
        self.tz = ZoneInfo(timezone_name)

    def _now_iso(self) -> str:
        return datetime.now(self.tz).isoformat()

    def _next_id(self, tasks: list[dict[str, Any]]) -> int:
        return max((int(t.get("id", 0)) for t in tasks), default=0) + 1

    def add_task(self, title: str | None = None) -> dict[str, Any]:
        if not isinstance(title, str) or not title.strip():
            return {
                "ok": False,
                "needs_clarification": True,
                "clarify": "title",
                "error": "What task would you like me to add?",
            }

        clean_title = " ".join(title.strip().split())
        if len(clean_title) > 200:
            return {"ok": False, "error": "That task title is too long (max 200 characters). Could you shorten it?"}

        tasks = self.store.load()
        for existing in tasks:
            if existing.get("status") == "pending" and existing.get("title", "").strip().lower() == clean_title.lower():
                return {
                    "ok": False,
                    "duplicate": True,
                    "error": f"'{existing['title']}' is already on your task list (#{existing['id']}). No duplicate added.",
                    "existing_task": existing,
                }

        task = {
            "id": self._next_id(tasks),
            "title": clean_title,
            "status": "pending",
            "created_at": self._now_iso(),
            "completed_at": None,
        }
        tasks.append(task)
        self.store.save(tasks)
        return {"ok": True, "task": task, "message": f"Added task #{task['id']}: {task['title']}"}

    def list_tasks(self, status: str = "all") -> dict[str, Any]:
        normalized = (status or "all").strip().lower()
        if normalized not in {"all", "pending", "completed"}:
            normalized = "all"
        tasks = self.store.load()
        if normalized != "all":
            tasks = [t for t in tasks if t.get("status") == normalized]
        return {
            "ok": True,
            "count": len(tasks),
            "tasks": tasks,
            "message": "No tasks found." if not tasks else f"Found {len(tasks)} task(s).",
        }

    def complete_task(self, task_id: int | None = None, title: str | None = None) -> dict[str, Any]:
        tasks = self.store.load()
        match, err = find_item(tasks, "task", task_id, title, only_pending=True)
        if err:
            return err
        assert match is not None
        match["status"] = "completed"
        match["completed_at"] = self._now_iso()
        self.store.save(tasks)
        return {"ok": True, "task": match, "message": f"Completed task #{match['id']}: {match['title']}"}

    def delete_task(self, task_id: int | None = None, title: str | None = None) -> dict[str, Any]:
        tasks = self.store.load()
        match, err = find_item(tasks, "task", task_id, title)
        if err:
            return err
        assert match is not None
        self.store.save([t for t in tasks if t["id"] != match["id"]])
        return {"ok": True, "deleted_task": match, "message": f"Deleted task #{match['id']}: {match['title']}"}

"""Validated tool registry and safe execution wrapper."""

from __future__ import annotations

import inspect
from typing import Any, Callable

from .memory import MemoryManager
from .rag import LocalRAG
from .reminders import ReminderManager
from .tasks import TaskManager


class ToolRegistry:
    """Registers assistant tools, exposes Ollama tool schemas, and validates all calls."""

    def __init__(
        self,
        tasks: TaskManager,
        reminders: ReminderManager,
        rag: LocalRAG,
        memory: MemoryManager,
    ) -> None:
        self.tasks = tasks
        self.reminders = reminders
        self.rag = rag
        self.memory = memory
        self._handlers: dict[str, Callable[..., dict[str, Any]]] = {
            "add_task": self.tasks.add_task,
            "list_tasks": self.tasks.list_tasks,
            "complete_task": self.tasks.complete_task,
            "delete_task": self.tasks.delete_task,
            "add_reminder": self.reminders.add_reminder,
            "list_reminders": self.reminders.list_reminders,
            "update_reminder": self.reminders.update_reminder,
            "complete_reminder": self.reminders.complete_reminder,
            "delete_reminder": self.reminders.delete_reminder,
            "add_note": self._add_note,
            "search_notes": self.rag.search,
            "set_preference": self.memory.set_preference,
        }

    def _add_note(self, text: str, title: str | None = None) -> dict[str, Any]:
        return self.rag.add_document(text=text, source="note", title=title or "note")

    def schemas(self) -> list[dict[str, Any]]:
        """Return OpenAI/Ollama-compatible tool definitions."""
        return [
            {
                "type": "function",
                "function": {
                    "name": "add_task",
                    "description": "Add a new task to the task list.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "title": {"type": "string", "description": "Short title of the task."}
                        },
                        "required": ["title"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "list_tasks",
                    "description": "List tasks from the task store (source of truth).",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "status": {
                                "type": "string",
                                "enum": ["all", "pending", "completed"],
                                "description": "Filter tasks by status.",
                            }
                        },
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "complete_task",
                    "description": "Mark a pending task as completed by task_id or title.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "task_id": {"type": "integer"},
                            "title": {"type": "string"},
                        },
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "delete_task",
                    "description": "Delete a task by task_id or title.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "task_id": {"type": "integer"},
                            "title": {"type": "string"},
                        },
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "add_reminder",
                    "description": "Schedule a reminder. Pass the user's raw time phrase in remind_at; Python validates and resolves the Asia/Dhaka datetime.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "title": {"type": "string", "description": "What to remind about."},
                            "remind_at": {
                                "type": "string",
                                "description": "Time phrase such as '4 PM', 'tomorrow at 9 AM', 'in 30 minutes', or '2026-12-25 16:00'.",
                            },
                        },
                        "required": ["title", "remind_at"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "list_reminders",
                    "description": "List reminders from the reminder store (source of truth).",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "status": {
                                "type": "string",
                                "enum": ["all", "pending", "completed"],
                            }
                        },
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "update_reminder",
                    "description": "Update an existing pending reminder's title or scheduled time.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "reminder_id": {"type": "integer"},
                            "title": {"type": "string"},
                            "new_title": {"type": "string"},
                            "new_remind_at": {"type": "string"},
                        },
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "complete_reminder",
                    "description": "Mark a pending reminder as completed.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "reminder_id": {"type": "integer"},
                            "title": {"type": "string"},
                        },
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "delete_reminder",
                    "description": "Delete a reminder by reminder_id or title.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "reminder_id": {"type": "integer"},
                            "title": {"type": "string"},
                        },
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "add_note",
                    "description": "Save a note for future semantic search (RAG). Not for tasks or reminders.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "text": {"type": "string"},
                            "title": {"type": "string"},
                        },
                        "required": ["text"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "search_notes",
                    "description": "Search past conversations, notes, and ingested documents via local RAG. Never use as source of truth for tasks or reminders.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "query": {"type": "string"},
                            "top_k": {"type": "integer"},
                        },
                        "required": ["query"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "set_preference",
                    "description": "Save a user preference (e.g. user_name, show_trace).",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "key": {"type": "string"},
                            "value": {"type": "string"},
                        },
                        "required": ["key", "value"],
                    },
                },
            },
        ]

    def execute(self, name: str, arguments: Any) -> dict[str, Any]:
        """Safely validate arguments and execute a registered tool."""
        if not isinstance(name, str) or name not in self._handlers:
            return {
                "ok": False,
                "error": f"Unknown tool '{name}'. Available tools: {', '.join(sorted(self._handlers))}",
            }

        if arguments is None:
            arguments = {}
        if not isinstance(arguments, dict):
            return {
                "ok": False,
                "error": f"Invalid arguments for '{name}': expected a JSON object.",
            }

        handler = self._handlers[name]
        # Be forgiving with small models: drop unknown keys and null values.
        try:
            accepted = inspect.signature(handler).parameters
            arguments = {k: v for k, v in arguments.items() if k in accepted and v is not None}
        except (TypeError, ValueError):
            pass
        try:
            return handler(**arguments)
        except TypeError as exc:
            return {"ok": False, "error": f"Invalid arguments for '{name}': {exc}"}
        except Exception as exc:
            return {"ok": False, "error": f"Tool '{name}' failed safely: {exc}"}

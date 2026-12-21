"""Local LLM clients: Ollama (qwen2.5:1.5b-instruct) and offline MockLLMClient."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

from .config import DEFAULT_OLLAMA_MODEL, DEFAULT_OLLAMA_URL, DEFAULT_TEMPERATURE
from .nlu import clean_reminder_title, extract_when_phrase, fix_typos, is_question


@dataclass
class LLMToolCall:
    name: str
    arguments: dict[str, Any] = field(default_factory=dict)


@dataclass
class LLMResponse:
    ok: bool
    content: str = ""
    tool_calls: list[LLMToolCall] = field(default_factory=list)
    error: str | None = None
    used_json_fallback: bool = False


def extract_json_tool_calls(text: str) -> list[LLMToolCall]:
    """Parse JSON tool calls embedded in plain text when native tool_calls are absent."""
    if not text or not text.strip():
        return []

    candidates: list[str] = re.findall(r"```(?:json)?\s*([\s\S]*?)```", text, re.IGNORECASE)
    candidates.append(text.strip())

    for raw in candidates:
        raw = raw.strip()
        if not raw.startswith(("{", "[")):
            continue
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            continue
        items = parsed if isinstance(parsed, list) else [parsed]
        calls: list[LLMToolCall] = []
        for item in items:
            if not isinstance(item, dict):
                continue
            tool_name = item.get("tool") or item.get("name")
            args = item.get("arguments", item.get("args", item.get("parameters", {})))
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except json.JSONDecodeError:
                    continue
            if isinstance(tool_name, str) and isinstance(args, dict):
                calls.append(LLMToolCall(name=tool_name, arguments=args))
        if calls:
            return calls
    return []


class BaseLLMClient:
    def chat(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> LLMResponse:
        raise NotImplementedError


class OllamaClient(BaseLLMClient):
    """Calls local Ollama /api/chat with native tool calling and JSON fallback."""

    def __init__(
        self,
        model: str = DEFAULT_OLLAMA_MODEL,
        base_url: str = DEFAULT_OLLAMA_URL,
        temperature: float = DEFAULT_TEMPERATURE,
        timeout: int = 60,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.temperature = temperature
        self.timeout = timeout

    def chat(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> LLMResponse:
        try:
            import requests
        except ImportError:
            return LLMResponse(ok=False, error="The 'requests' package is not installed. Run: pip install requests")

        payload = {
            "model": self.model,
            "messages": messages,
            "tools": tools,
            "stream": False,
            "options": {"temperature": self.temperature},
        }
        try:
            resp = requests.post(f"{self.base_url}/api/chat", json=payload, timeout=self.timeout)
            resp.raise_for_status()
            data = resp.json()
        except Exception as exc:
            return LLMResponse(
                ok=False,
                error=(
                    f"Ollama is unavailable at {self.base_url} ({type(exc).__name__}). "
                    "Make sure Ollama is running (`ollama serve`) and the model is pulled "
                    f"(`ollama pull {self.model}`), or start the app with `--mock`."
                ),
            )

        message = data.get("message", {}) if isinstance(data, dict) else {}
        content = str(message.get("content") or "").strip()
        tool_calls: list[LLMToolCall] = []
        for call in message.get("tool_calls") or []:
            fn = call.get("function", {}) if isinstance(call, dict) else {}
            name = fn.get("name")
            args = fn.get("arguments", {})
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except json.JSONDecodeError:
                    args = None  # invalid JSON from model -> ignored, intent fallback takes over
            if isinstance(name, str) and isinstance(args, dict):
                tool_calls.append(LLMToolCall(name=name, arguments=args))

        if not tool_calls and content:
            fallback_calls = extract_json_tool_calls(content)
            if fallback_calls:
                return LLMResponse(ok=True, content="", tool_calls=fallback_calls, used_json_fallback=True)

        return LLMResponse(ok=True, content=content, tool_calls=tool_calls)


_EVENT_RE = re.compile(
    r"\b(meeting|meet|appointment|call|class|exam|test|interview|flight|train|bus|dinner|lunch|"
    r"breakfast|party|deadline|standup|stand-up|doctor|dentist|gym|workout|presentation|demo|"
    r"session|lecture|event|birthday|wedding|pickup|pick up|payment|bill|submit|review|visit)\b",
    re.IGNORECASE,
)
_PERSONAL_RE = re.compile(
    r"\bi\s+(?:have|got|need\s+to|have\s+to|must|should|gotta|will|am\s+having)\b|\bi'?ve\s+got\b|\bthere(?:'s|\s+is)\b",
    re.IGNORECASE,
)
_CLAUSE_SPLIT = re.compile(
    r"\s+(?:and|then|also)\s+(?=(?:please\s+)?(?:list|show|tell|what|add|remind|delete|remove|complete|mark|set)\b)",
    re.IGNORECASE,
)


def detect_intents(text: str) -> list[LLMToolCall]:
    """Deterministic intent parser used by mock mode and as a safety net for small models."""
    calls: list[LLMToolCall] = []
    for clause in _CLAUSE_SPLIT.split(fix_typos(text)):
        calls.extend(_detect_clause(clause.strip()))
    return calls


def _detect_clause(clause: str) -> list[LLMToolCall]:
    low = clause.lower()
    if not low:
        return []
    question = is_question(clause)

    # Listing / checking
    listing: list[LLMToolCall] = []
    changing = re.search(r"\b(remind|add|create|put|set|delete|remove|complete|finish|mark|cancel|done)\b", low)
    if not changing and re.search(r"\b(list|show|view|see|display|what|which|any|my)\b.*\b(tasks?|to-?dos?)\b", low):
        listing.append(LLMToolCall("list_tasks", {"status": "all"}))
    if not changing and (
        re.search(r"\b(list|show|view|see|display|upcoming)\b.*\b(reminders?|meetings?|schedule|appointments?|events?)\b", low)
        or (question and re.search(r"\b(reminders?|meetings?|schedule|appointments?|events?|plans?)\b", low))
    ):
        listing.append(LLMToolCall("list_reminders", {"status": "all"}))
    if listing:
        return listing

    # Complete / delete by number
    for verb_re, suffix in ((r"\b(complete|finish|done|mark|tick)\b", "complete"), (r"\b(delete|remove|cancel|drop)\b", "delete")):
        if re.search(verb_re, low):
            m = re.search(r"\b(task|reminder)s?\s*(?:number\s*|no\.?\s*)?#?(\d+)", low)
            if m:
                key = "task_id" if m.group(1) == "task" else "reminder_id"
                return [LLMToolCall(f"{suffix}_{m.group(1)}", {key: int(m.group(2))})]

    # Notes / RAG
    m_note = re.search(r"\b(?:save|add|write|take|make)\s+(?:a\s+)?note\s*(?:that|about)?\s*[:\-]?\s*(.+)", clause, re.IGNORECASE)
    if m_note:
        return [LLMToolCall("add_note", {"text": m_note.group(1).strip()})]
    if re.search(r"\b(search|find|look up|lookup)\b.*\b(notes?|docs?|documents?|history|conversations?)\b", low):
        query = re.sub(r"(?i)^.*?\b(?:for|about)\s+", "", clause).strip() or clause
        return [LLMToolCall("search_notes", {"query": query, "top_k": 3})]

    if question:
        return []

    # Explicit task
    m_task = re.search(
        r"\b(?:add|create|new|put)\s+(?:a\s+|new\s+)?(?:task|to-?do)\s*(?:to\s+|called\s+|:|-)?\s*(.*)",
        clause,
        re.IGNORECASE,
    )
    m_task_list = re.search(r"\b(?:add|put)\s+(.+?)\s+(?:to|on|in)\s+(?:my\s+)?(?:task|to-?do)\s*list\b", clause, re.IGNORECASE)
    when = extract_when_phrase(clause)
    if m_task_list:
        return [LLMToolCall("add_task", {"title": m_task_list.group(1).strip(" .")})]
    if m_task and not re.search(r"\b(remind|reminder)\b", low):
        return [LLMToolCall("add_task", {"title": re.sub(r"\s+(?:to|on)\s+my\s+(?:task\s+)?list\s*$", "", m_task.group(1), flags=re.IGNORECASE).strip(" .")})]

    # Reminder
    reminder_words = re.search(r"\b(remind|reminder|alarm|alert)\b|don'?t\s+let\s+me\s+forget", low)
    if reminder_words or (when and (_EVENT_RE.search(low) or _PERSONAL_RE.search(low))):
        return [LLMToolCall("add_reminder", {"title": clean_reminder_title(clause), "remind_at": when})]

    # Implicit task: "I need to buy groceries"
    if re.search(r"\bi\s+(?:need\s+to|have\s+to|must|should|gotta)\b", low):
        return [LLMToolCall("add_task", {"title": clean_reminder_title(clause)})]
    return []


def summarize_tool_results(results: list[dict[str, Any]]) -> str:
    """Build a truthful, human-friendly reply directly from tool results."""
    lines: list[str] = []
    for res in results:
        if not res.get("ok"):
            lines.append(res.get("error") or "Something went wrong, nothing was changed.")
            for item in res.get("matches") or []:
                extra = f" ({item['remind_at']})" if item.get("remind_at") else ""
                lines.append(f"  - #{item.get('id')}: {item.get('title')}{extra}")
            continue
        if "tasks" in res:
            tasks = res["tasks"]
            if not tasks:
                lines.append("You have no tasks right now.")
            else:
                lines.append("Your tasks:")
                lines.extend(f"  - #{t['id']} [{t['status']}] {t['title']}" for t in tasks)
        elif "reminders" in res:
            rems = res["reminders"]
            if not rems:
                lines.append("You have no reminders right now.")
            else:
                lines.append("Your reminders:")
                lines.extend(f"  - #{r['id']} [{r['status']}] {r['title']} @ {r['remind_at']}" for r in rems)
        elif "results" in res:
            hits = res["results"]
            if not hits:
                lines.append("No matching notes or documents were found.")
            else:
                lines.append("Matching notes/documents:")
                lines.extend(f"  - [{h.get('source')}] {h.get('title')}: {h.get('text')}" for h in hits)
        else:
            lines.append(res.get("message", "Done."))
    return "\n".join(lines)


class MockLLMClient(BaseLLMClient):
    """Deterministic offline LLM stub for testing and local demos without Ollama."""

    def chat(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> LLMResponse:
        if messages and messages[-1].get("role") == "tool":
            outputs: list[dict[str, Any]] = []
            for msg in reversed(messages):
                if msg.get("role") != "tool":
                    break
                try:
                    outputs.append(json.loads(msg["content"]))
                except (json.JSONDecodeError, KeyError, TypeError):
                    outputs.append({"ok": False, "error": str(msg.get("content"))})
            outputs.reverse()
            return LLMResponse(ok=True, content=summarize_tool_results(outputs))

        user_msg = next((str(m.get("content", "")) for m in reversed(messages) if m.get("role") == "user"), "")
        calls = detect_intents(user_msg)
        if calls:
            return LLMResponse(ok=True, tool_calls=calls)
        return LLMResponse(
            ok=True,
            content=(
                "I'm your local Task & Reminder Assistant (mock mode). "
                "You can ask me to add/list/complete/delete tasks, set or manage reminders, "
                "or save and search notes."
            ),
        )

    _summarize_tool_results = staticmethod(summarize_tool_results)

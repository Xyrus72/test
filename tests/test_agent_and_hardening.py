"""Phase 6 tests: Agent loop, JSON fallback, max_steps, and hardening edge cases."""

from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from assistant.agent import AgentController
from assistant.llm import BaseLLMClient, LLMResponse, LLMToolCall, MockLLMClient, OllamaClient, extract_json_tool_calls
from assistant.memory import MemoryManager
from assistant.rag import LocalRAG
from assistant.reminders import ReminderManager
from assistant.tasks import TaskManager
from assistant.tools import ToolRegistry

TZ = ZoneInfo("Asia/Dhaka")
FIXED_NOW = datetime(2026, 12, 21, 15, 0, 0, tzinfo=TZ)


def _make_agent(tmp_path: Path, llm: BaseLLMClient, max_steps: int = 4) -> AgentController:
    tasks = TaskManager(tmp_path / "tasks.json")
    reminders = ReminderManager(tmp_path / "reminders.json", clock=lambda: FIXED_NOW)
    memory = MemoryManager(tmp_path / "history.json", tmp_path / "prefs.json")
    rag = LocalRAG(tmp_path / "notes.json", enable_embeddings=False)
    tools = ToolRegistry(tasks=tasks, reminders=reminders, rag=rag, memory=memory)
    return AgentController(llm=llm, tools=tools, memory=memory, rag=rag, max_steps=max_steps)


def test_multi_tool_prompt_and_trace(tmp_path: Path) -> None:
    agent = _make_agent(tmp_path, MockLLMClient())
    agent.handle("Add task Prepare sprint demo")

    res = agent.handle("Remind me to review the PR at 4 PM and list my current tasks")
    assert "Review the PR" in res.response or "review the PR" in res.response
    assert "Prepare sprint demo" in res.response
    assert len(res.trace["steps"]) == 2
    called_tools = [c["tool"] for c in res.trace["steps"][0]["calls"]]
    assert "add_reminder" in called_tools
    assert "list_tasks" in called_tools


def test_empty_prompt_and_general_question(tmp_path: Path) -> None:
    agent = _make_agent(tmp_path, MockLLMClient())

    empty = agent.handle("   ")
    assert "type a message" in empty.response.lower()

    general = agent.handle("Hello, what can you do?")
    assert "assistant" in general.response.lower()
    assert len(general.trace["steps"]) == 1


def test_json_fallback_parser() -> None:
    raw = '```json\n{"tool": "add_task", "arguments": {"title": "Ship release"}}\n```'
    calls = extract_json_tool_calls(raw)
    assert len(calls) == 1
    assert calls[0].name == "add_task"
    assert calls[0].arguments == {"title": "Ship release"}

    assert extract_json_tool_calls("{invalid json") == []


def test_hardening_unknown_tool_max_steps_and_false_success_guard(tmp_path: Path) -> None:
    class InfiniteLoopLLM(BaseLLMClient):
        def __init__(self) -> None:
            self.n = 0

        def chat(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> LLMResponse:
            self.n += 1  # a different call every time so the repeat-guard doesn't stop it
            return LLMResponse(ok=True, tool_calls=[LLMToolCall("add_note", {"text": f"note {self.n}"})])

    loop_agent = _make_agent(tmp_path / "loop", InfiniteLoopLLM(), max_steps=4)
    loop_res = loop_agent.handle("List tasks forever")
    assert "maximum step limit" in loop_res.response.lower()

    class UnknownToolAndFalseSuccessLLM(BaseLLMClient):
        def __init__(self) -> None:
            self.calls = 0

        def chat(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> LLMResponse:
            self.calls += 1
            if self.calls == 1:
                return LLMResponse(ok=True, tool_calls=[LLMToolCall("nonexistent_tool", {})])
            return LLMResponse(ok=True, content="Task added successfully!")

    guard_agent = _make_agent(tmp_path / "guard", UnknownToolAndFalseSuccessLLM())
    guard_res = guard_agent.handle("Do something invalid")
    assert "unknown tool" in guard_res.response.lower()
    assert "successfully" not in guard_res.response.lower()


def test_ollama_unavailable_handled_gracefully(tmp_path: Path) -> None:
    # Point to an unused localhost port so connection fails immediately
    offline_ollama = OllamaClient(base_url="http://127.0.0.1:1", timeout=2)
    agent = _make_agent(tmp_path / "offline", offline_ollama)
    res = agent.handle("List my tasks")
    assert "ollama is unavailable" in res.response.lower()
    assert res.trace["steps"][0]["type"] == "llm_error"

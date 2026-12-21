"""Conversation-flow tests: typos, AM/PM questions, follow-up answers, past times,
missing titles, questions vs. commands, and a misbehaving LLM."""

from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pytest

from assistant.agent import AgentController
from assistant.datetime_utils import resolve_datetime
from assistant.llm import BaseLLMClient, LLMResponse, LLMToolCall, MockLLMClient
from assistant.memory import MemoryManager
from assistant.nlu import clean_reminder_title, extract_when_phrase
from assistant.rag import LocalRAG
from assistant.reminders import ReminderManager
from assistant.tasks import TaskManager
from assistant.tools import ToolRegistry

TZ = ZoneInfo("Asia/Dhaka")
NOW = datetime(2026, 12, 21, 15, 45, 0, tzinfo=TZ)  # Monday 3:45 PM


def make_agent(tmp_path: Path, llm: BaseLLMClient | None = None) -> AgentController:
    tasks = TaskManager(tmp_path / "tasks.json")
    reminders = ReminderManager(tmp_path / "reminders.json", clock=lambda: NOW)
    memory = MemoryManager(tmp_path / "history.json", tmp_path / "prefs.json")
    rag = LocalRAG(tmp_path / "notes.json", enable_embeddings=False)
    tools = ToolRegistry(tasks=tasks, reminders=reminders, rag=rag, memory=memory)
    return AgentController(llm=llm or MockLLMClient(), tools=tools, memory=memory, rag=rag)


def reminders_of(agent: AgentController) -> list[dict[str, Any]]:
    return agent.tools.reminders.list_reminders()["reminders"]


@pytest.mark.parametrize(
    "text,expected",
    [
        ("i have meeting at tmorrow 10", "tomorrow 10"),
        ("remind me to call mom at 5 pm", "at 5 pm"),
        ("I have a meeting tomorrow at 10.30 am", "tomorrow at 10.30 am"),
        ("dentist in 2 hours", "in 2 hours"),
        ("review PR 42 tomorrow 9am", "tomorrow 9am"),
    ],
)
def test_extract_when_phrase(text: str, expected: str) -> None:
    assert extract_when_phrase(text).lower() == expected


def test_clean_titles() -> None:
    assert clean_reminder_title("i have meeting at tmorrow 10") == "meeting"
    assert clean_reminder_title("Remind me to review the PR at 4 PM") == "review the PR"
    assert clean_reminder_title("set a reminder for my meeting at 12.30 pm") == "meeting"
    assert clean_reminder_title("remind me at 5 pm") == ""


@pytest.mark.parametrize(
    "phrase,kind",
    [
        ("at 10", "ampm"),
        ("tomorrow 10", "ampm"),
        ("3.30", "ampm"),
        ("tomorrow", "time"),
        ("tomorrow morning", "time"),
        ("", "when"),
        ("whenever", "when"),
        ("10 am", "past"),
        ("2025-01-01 10:00", "past_date"),
        ("2026-02-30 10:00", "when"),
        ("25:99", "time"),
    ],
)
def test_resolver_asks_instead_of_failing(phrase: str, kind: str) -> None:
    res = resolve_datetime(phrase, now=NOW)
    assert res.ok is False
    assert res.needs_clarification is True
    assert res.clarify_kind == kind
    assert res.error and res.error.strip()


@pytest.mark.parametrize(
    "phrase,expected",
    [
        ("tomorrow 10 am", datetime(2026, 12, 22, 10, 0, tzinfo=TZ)),
        ("tmrw at 9.15pm", datetime(2026, 12, 22, 21, 15, tzinfo=TZ)),
        ("tonight at 9", datetime(2026, 12, 21, 21, 0, tzinfo=TZ)),
        ("tomorrow morning 8", datetime(2026, 12, 22, 8, 0, tzinfo=TZ)),
        ("16:30", datetime(2026, 12, 21, 16, 30, tzinfo=TZ)),
        ("5 o'clock pm", datetime(2026, 12, 21, 17, 0, tzinfo=TZ)),
        ("noon tomorrow", datetime(2026, 12, 22, 12, 0, tzinfo=TZ)),
        ("dec 25 at 6 pm", datetime(2026, 12, 25, 18, 0, tzinfo=TZ)),
        ("next friday 3 pm", datetime(2026, 12, 25, 15, 0, tzinfo=TZ)),
        ("in half an hour", datetime(2026, 12, 21, 16, 15, tzinfo=TZ)),
    ],
)
def test_resolver_understands_natural_phrases(phrase: str, expected: datetime) -> None:
    res = resolve_datetime(phrase, now=NOW)
    assert res.ok is True, res.error
    assert res.dt == expected


def test_typo_meeting_asks_ampm_then_saves(tmp_path: Path) -> None:
    agent = make_agent(tmp_path)
    first = agent.handle("i have meeting at tmorrow 10")
    assert "AM or" in first.response and "PM" in first.response
    assert reminders_of(agent) == []

    second = agent.handle("am")
    rems = reminders_of(agent)
    assert len(rems) == 1
    assert rems[0]["title"] == "meeting"
    assert rems[0]["remind_at"].startswith("2026-12-22T10:00")
    assert "Reminder #1 set" in second.response


def test_bare_hour_today_asks_ampm(tmp_path: Path) -> None:
    agent = make_agent(tmp_path)
    assert "AM or" in agent.handle("I have a meeting at 10").response
    agent.handle("pm")
    assert reminders_of(agent)[0]["remind_at"].startswith("2026-12-21T22:00")


def test_past_time_offers_tomorrow(tmp_path: Path) -> None:
    agent = make_agent(tmp_path)
    res = agent.handle("remind me to call mom at 10 am")
    assert "tomorrow" in res.response.lower()
    assert reminders_of(agent) == []
    agent.handle("yes")
    assert reminders_of(agent)[0]["remind_at"].startswith("2026-12-22T10:00")


def test_missing_time_and_missing_title(tmp_path: Path) -> None:
    agent = make_agent(tmp_path)
    assert "what time" in agent.handle("remind me to pay rent tomorrow").response.lower()
    agent.handle("9 am")
    assert reminders_of(agent)[0]["title"] == "pay rent"

    assert "what should i remind you about" in agent.handle("remind me at 6 pm").response.lower()
    agent.handle("call John")
    titles = {r["title"] for r in reminders_of(agent)}
    assert titles == {"pay rent", "call John"}


def test_cancel_and_moving_on(tmp_path: Path) -> None:
    agent = make_agent(tmp_path)
    agent.handle("i have meeting at 10")
    assert "cancel" in agent.handle("cancel").response.lower()
    assert reminders_of(agent) == []

    agent.handle("i have meeting at 10")
    res = agent.handle("add task buy milk")  # new command instead of answering
    assert "buy milk" in res.response.lower()
    assert agent.tools.tasks.list_tasks()["count"] == 1


def test_question_does_not_create_anything(tmp_path: Path) -> None:
    agent = make_agent(tmp_path)
    res = agent.handle("do i have any meeting tomorrow?")
    assert reminders_of(agent) == []
    assert "no reminders" in res.response.lower()


def test_ambiguous_complete_asks_which_one(tmp_path: Path) -> None:
    agent = make_agent(tmp_path)
    agent.handle("add task review PR")
    agent.handle("add task review design")
    res = agent.tools.execute("complete_task", {"title": "review"})
    assert res["needs_clarification"] is True and res["clarify"] == "match"
    assert len(res["matches"]) == 2


def test_small_llm_that_lies_and_invents_times(tmp_path: Path) -> None:
    class LyingLLM(BaseLLMClient):
        def chat(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> LLMResponse:
            if messages[-1]["role"] == "tool":
                return LLMResponse(ok=True, content="All set!")
            return LLMResponse(ok=True, content="I've added your meeting for 10 AM tomorrow!")

    agent = make_agent(tmp_path, LyingLLM())
    res = agent.handle("i have meeting at tmorrow 10")
    # Python intent fallback runs the real tool, which asks for AM/PM instead of a false success
    assert "AM or" in res.response
    assert reminders_of(agent) == []

    class InventingLLM(BaseLLMClient):
        def chat(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> LLMResponse:
            if messages[-1]["role"] == "tool":
                return LLMResponse(ok=True, content="Done.")
            return LLMResponse(
                ok=True,
                tool_calls=[LLMToolCall("add_reminder", {"title": "Meeting", "remind_at": "2026-12-22T10:00:00", "priority": "high"})],
            )

    agent2 = make_agent(tmp_path / "b", InventingLLM())
    res2 = agent2.handle("i have meeting at tmorrow 10")
    assert "AM or" in res2.response  # invented ISO time ignored; Python asks the user

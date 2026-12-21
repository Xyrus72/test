"""Agent controller: bounded tool loop (max_steps=4), Python-side validation,
follow-up clarification memory, and an execution trace per request."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

from .config import DEFAULT_MAX_STEPS
from .datetime_utils import resolve_datetime
from .llm import BaseLLMClient, LLMToolCall, MockLLMClient, detect_intents, summarize_tool_results
from .memory import MemoryManager
from .nlu import clean_reminder_title, extract_when_phrase, fix_typos, is_question
from .rag import LocalRAG
from .tools import ToolRegistry

SYSTEM_PROMPT = """You are a helpful, accurate local Task & Reminder Assistant.

Decide carefully whether the user is asking for an action or just chatting:
1. ADD A REMINDER (`add_reminder`):
   - Call ONLY when the user wants to be reminded of something or mentions a personal event/appointment with a date or time (e.g. "Remind me to review the PR at 4 PM", "Set a reminder for my meeting at 5.30 PM", "I have a doctor appointment tomorrow at 10 AM").
   - Pass the user's raw time words in `remind_at` exactly as said (e.g. "tomorrow 10"). Do NOT convert, guess AM/PM, or invent a time; Python validates and resolves dates/times in Asia/Dhaka and will ask the user if anything is unclear.
2. ADD A TASK (`add_task`):
   - Call ONLY when the user wants to save a to-do item with no specific scheduled time (e.g. "Add task Finish documentation", "I need to buy groceries", "Put deploy staging on my list").
3. VIEW / UPDATE / COMPLETE / DELETE:
   - Use `list_tasks` / `list_reminders` when the user asks what is on their list or checks if something is scheduled (do NOT add anything when they are only asking).
   - Use `complete_task`, `delete_task`, `update_reminder`, `complete_reminder`, `delete_reminder` when modifying or removing existing items.
4. NOTES & RAG (`add_note`, `search_notes`):
   - Use ONLY for saving or searching notes, documents, and past conversations.
   - NEVER use RAG as the source of truth for tasks or reminders.
5. GENERAL CONVERSATION (NO TOOL):
   - If the user is greeting you, asking a general question, or just chatting without requesting a task, reminder, note, or preference change, reply directly and concisely without calling any tool.
6. STRICT TRUTHFULNESS:
   - NEVER claim an action succeeded unless the tool actually returned {"ok": true}.
   - If a tool returns an error or `needs_clarification`, ask the user the question from the tool result.
"""

CANCEL_WORDS = {"cancel", "no", "nope", "nah", "never mind", "nevermind", "forget it", "stop", "don't", "dont"}
YES_WORDS = {"yes", "y", "yeah", "yep", "yup", "sure", "ok", "okay", "yes please", "do it", "correct", "please do", "go ahead"}
NEW_COMMAND_RE = re.compile(
    r"^(?:please\s+)?(?:remind|add|create|list|show|delete|remove|complete|mark|search|find|save|set|what|do i|i have|i need)\b",
    re.IGNORECASE,
)
SUCCESS_CLAIM_RE = re.compile(
    r"\b(i'?ve added|i have added|added|i'?ve set|i have set|scheduled|saved|created|reminder (?:is )?set|i'?ll remind)\b",
    re.IGNORECASE,
)
ADD_TOOLS = {"add_reminder", "add_task"}


@dataclass
class AgentTurnResult:
    response: str
    trace: dict[str, Any] = field(default_factory=dict)


def _signature(call: LLMToolCall) -> str:
    return json.dumps([call.name, call.arguments], sort_keys=True, default=str)


class AgentController:
    """Runs a bounded tool-calling loop and records an execution trace per request."""

    def __init__(
        self,
        llm: BaseLLMClient,
        tools: ToolRegistry,
        memory: MemoryManager,
        rag: LocalRAG | None = None,
        max_steps: int = DEFAULT_MAX_STEPS,
    ) -> None:
        self.llm = llm
        self.tools = tools
        self.memory = memory
        self.rag = rag
        self.max_steps = max_steps
        # Remembers an unfinished action (e.g. waiting for AM/PM) across turns.
        self.pending: dict[str, Any] | None = None

    # ------------------------------------------------------------------ helpers
    def _finish(self, prompt: str, answer: str, steps: list[dict[str, Any]]) -> AgentTurnResult:
        trace = {"prompt": prompt, "steps": steps, "final_answer": answer}
        if self.pending:
            trace["awaiting"] = {"tool": self.pending["tool"], "question": self.pending["kind"]}
        try:
            self.memory.add_turn(prompt, answer, trace=trace)
            if self.rag is not None:
                self.rag.add_document(f"User: {prompt}\nAssistant: {answer}", source="conversation", title="past_turn")
        except Exception:
            pass  # memory problems must never break a reply
        return AgentTurnResult(response=answer, trace=trace)

    def _remember_clarification(self, call: LLMToolCall, result: dict[str, Any]) -> None:
        if result.get("needs_clarification"):
            self.pending = {"tool": call.name, "args": dict(call.arguments), "kind": result.get("clarify") or "when"}

    def _time_key(self, tool: str) -> str:
        return "remind_at" if tool == "add_reminder" else "new_remind_at"

    def _merge_time(self, original: str, reply: str, kind: str) -> str:
        now = self.tools.reminders.now()
        tz = self.tools.reminders.timezone_name
        combined = f"{original} {reply}".strip()
        candidates = [combined, reply] if original else [reply]
        parsed = [(c, resolve_datetime(c, now=now, timezone_name=tz)) for c in candidates]
        for cand, res in parsed:
            if res.ok:
                return cand
        for cand, res in parsed:
            if res.clarify_kind != kind:
                return cand
        return combined

    def _resolve_pending(self, prompt: str) -> AgentTurnResult | None:
        """Use the user's reply to finish the action we asked about last turn."""
        pending, self.pending = self.pending, None
        assert pending is not None
        reply = fix_typos(prompt).strip()
        low = reply.lower().strip(" .!?")
        tool, kind = pending["tool"], pending["kind"]
        args = dict(pending["args"])

        if low in CANCEL_WORDS:
            return self._finish(prompt, "Okay, cancelled. Nothing was saved.", [{"step": 1, "type": "clarification_cancelled"}])

        if kind == "title":
            if NEW_COMMAND_RE.match(low):
                return None
            args["title"] = clean_reminder_title(reply) or reply if tool == "add_reminder" else reply.strip(" .")
        elif kind in {"match", "target"}:
            m = re.fullmatch(r"(?:number\s*|no\.?\s*|#)?\s*(\d+)", low)
            id_key = "task_id" if tool.endswith("task") else "reminder_id"
            if m:
                args[id_key] = int(m.group(1))
                args.pop("title", None)
            elif NEW_COMMAND_RE.match(low):
                return None
            else:
                args["title"] = reply
                args.pop(id_key, None)
        else:  # when | time | ampm | past | past_date
            tk = self._time_key(tool)
            if kind == "past" and low in YES_WORDS:
                args[tk] = f"{args.get(tk) or ''} tomorrow".strip()
            else:
                looks_like_time = bool(extract_when_phrase(reply)) or bool(
                    re.fullmatch(r"(?:am|pm|\d{1,2}(?:[:.]\d{2})?\s*(?:am|pm)?)", low)
                )
                if not looks_like_time:
                    return None  # user moved on to something else
                args[tk] = self._merge_time(str(args.get(tk) or ""), reply, kind)

        call = LLMToolCall(tool, args)
        result = self.tools.execute(tool, args)
        self._remember_clarification(call, result)
        steps = [
            {
                "step": 1,
                "type": "clarification_resolved",
                "calls": [{"tool": tool, "arguments": args, "result": result}],
            }
        ]
        answer = summarize_tool_results([result])
        steps.append({"step": 2, "type": "final_response", "source": "tool_result", "content": answer})
        return self._finish(prompt, answer, steps)

    def _postprocess(self, calls: list[LLMToolCall], prompt: str) -> list[LLMToolCall]:
        """Python owns titles, times and intent sanity - not the LLM."""
        if is_question(prompt) and any(c.name in ADD_TOOLS for c in calls):
            calls = [c for c in calls if c.name not in ADD_TOOLS] or detect_intents(prompt) or [
                LLMToolCall("list_reminders", {"status": "all"}),
                LLMToolCall("list_tasks", {"status": "all"}),
            ]

        single_reminder = sum(1 for c in calls if c.name == "add_reminder") == 1
        when = extract_when_phrase(prompt)
        cleaned: list[LLMToolCall] = []
        for c in calls:
            args = dict(c.arguments) if isinstance(c.arguments, dict) else {}
            name = c.name
            # A reminder needs a time: no time words and no "remind" -> it's really a task.
            if name == "add_reminder" and single_reminder and not when and not re.search(r"\b(remind|reminder|alarm)\b", prompt, re.IGNORECASE):
                name, args = "add_task", {"title": args.get("title") or clean_reminder_title(prompt)}
            # A "task" with a time and no explicit "task" word -> it's really a reminder.
            elif name == "add_task" and when and len(calls) == 1 and not re.search(r"\b(task|to-?do|list)\b", prompt, re.IGNORECASE):
                name, args = "add_reminder", {"title": args.get("title") or ""}
                single_reminder = True
            if name == "add_reminder":
                if single_reminder:
                    args["remind_at"] = when  # time words come from the user, never invented
                title = clean_reminder_title(str(args.get("title") or ""))
                if not title and single_reminder:
                    title = clean_reminder_title(prompt)
                args["title"] = title
            elif name == "add_task" and isinstance(args.get("title"), str):
                args["title"] = args["title"].strip(" .")
            cleaned.append(LLMToolCall(name, args))
        return cleaned

    # --------------------------------------------------------------------- main
    def handle(self, user_prompt: str) -> AgentTurnResult:
        if not isinstance(user_prompt, str) or not user_prompt.strip():
            msg = "Please type a message, for example: 'Remind me to call Mom at 5 PM'."
            return AgentTurnResult(response=msg, trace={"prompt": user_prompt, "steps": [], "final_answer": msg})

        clean_prompt = user_prompt.strip()
        try:
            if self.pending:
                resolved = self._resolve_pending(clean_prompt)
                if resolved is not None:
                    return resolved
            return self._run_loop(clean_prompt)
        except Exception as exc:  # last-resort guard: never crash the app
            self.pending = None
            msg = f"Sorry, something went wrong while handling that ({type(exc).__name__}). Nothing was changed. Please try again."
            return self._finish(clean_prompt, msg, [{"step": 1, "type": "internal_error", "error": str(exc)}])

    def _run_loop(self, clean_prompt: str) -> AgentTurnResult:
        parse_prompt = fix_typos(clean_prompt)
        prefs = self.memory.get_preferences()
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": f"{SYSTEM_PROMPT}\nUser preferences: {json.dumps(prefs)}"}
        ]
        for turn in self.memory.get_recent_history(limit=4):
            messages.append({"role": "user", "content": str(turn.get("user", ""))})
            messages.append({"role": "assistant", "content": str(turn.get("assistant", ""))})
        messages.append({"role": "user", "content": parse_prompt})

        trace_steps: list[dict[str, Any]] = []
        tool_schemas = self.tools.schemas()
        executed: dict[str, dict[str, Any]] = {}
        final_answer = ""

        for step_num in range(1, self.max_steps + 1):
            llm_resp = self.llm.chat(messages=messages, tools=tool_schemas)
            if not llm_resp.ok:
                final_answer = llm_resp.error or "The local LLM could not be reached."
                trace_steps.append({"step": step_num, "type": "llm_error", "error": final_answer})
                break

            used_intent_fallback = False
            # Small local models sometimes answer "I've added it" without calling a tool.
            # On the first step, fall back to Python intent detection so tools really run.
            if step_num == 1 and not llm_resp.tool_calls and not isinstance(self.llm, MockLLMClient):
                intents = detect_intents(parse_prompt)
                if intents:
                    llm_resp.tool_calls = intents
                    used_intent_fallback = True

            calls = self._postprocess(llm_resp.tool_calls, parse_prompt) if llm_resp.tool_calls else []
            new_calls = [c for c in calls if _signature(c) not in executed]

            if calls and not new_calls:
                # Model is repeating itself - answer from the real results we already have.
                final_answer = summarize_tool_results(list(executed.values()))
                trace_steps.append({"step": step_num, "type": "final_response", "source": "tool_results", "content": final_answer})
                break

            if new_calls:
                step_record: dict[str, Any] = {
                    "step": step_num,
                    "type": "tool_calls",
                    "used_json_fallback": llm_resp.used_json_fallback,
                    "used_intent_fallback": used_intent_fallback,
                    "calls": [],
                }
                messages.append(
                    {
                        "role": "assistant",
                        "content": llm_resp.content,
                        "tool_calls": [{"function": {"name": c.name, "arguments": c.arguments}} for c in new_calls],
                    }
                )
                results: list[dict[str, Any]] = []
                for call in new_calls:
                    result = self.tools.execute(call.name, call.arguments)
                    executed[_signature(call)] = result
                    results.append(result)
                    step_record["calls"].append({"tool": call.name, "arguments": call.arguments, "result": result})
                    messages.append({"role": "tool", "name": call.name, "content": json.dumps(result, ensure_ascii=False, default=str)})
                trace_steps.append(step_record)

                if any(not r.get("ok") for r in results):
                    # Validation failed or info is missing: answer straight from Python
                    # (truthful, friendly) and remember what we asked.
                    for call, result in zip(new_calls, results):
                        if result.get("needs_clarification"):
                            self._remember_clarification(call, result)
                            break
                    final_answer = summarize_tool_results(results)
                    trace_steps.append({"step": step_num + 1, "type": "final_response", "source": "python_validation", "content": final_answer})
                    break

                # For list_tasks / list_reminders, format directly from the JSON source of truth
                # so small local models (1.5B) can never scramble or hallucinate list items.
                if all(c.name in {"list_tasks", "list_reminders"} for c in new_calls):
                    final_answer = summarize_tool_results(results)
                    trace_steps.append({"step": step_num + 1, "type": "final_response", "source": "source_of_truth", "content": final_answer})
                    break
                continue

            final_answer = llm_resp.content.strip() or "Done."
            if not executed and SUCCESS_CLAIM_RE.search(final_answer):
                final_answer = (
                    "I haven't saved anything yet. Tell me what to save, for example "
                    "'Remind me to call Mom at 5 PM' or 'Add task Buy groceries'."
                )
            elif executed and any(not r.get("ok") for r in executed.values()) and SUCCESS_CLAIM_RE.search(final_answer):
                final_answer = summarize_tool_results(list(executed.values()))
            trace_steps.append({"step": step_num, "type": "final_response", "source": "llm", "content": final_answer})
            break
        else:
            final_answer = (
                f"Stopped after reaching the maximum step limit ({self.max_steps} steps). "
                + (summarize_tool_results(list(executed.values())) if executed else "Please rephrase your request.")
            )
            trace_steps.append({"step": self.max_steps, "type": "max_steps_reached"})

        return self._finish(clean_prompt, final_answer, trace_steps)

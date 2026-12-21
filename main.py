"""CLI entry point for the Local AI Task & Reminder Assistant."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from assistant.agent import AgentController
from assistant.config import AppConfig, DEFAULT_OLLAMA_MODEL, DEFAULT_OLLAMA_URL
from assistant.llm import MockLLMClient, OllamaClient
from assistant.memory import MemoryManager
from assistant.rag import LocalRAG
from assistant.reminders import ReminderManager, ReminderScheduler
from assistant.tasks import TaskManager
from assistant.tools import ToolRegistry
from assistant.voice import VoiceInput, review_transcription


def build_assistant(config: AppConfig) -> tuple[AgentController, ReminderScheduler, LocalRAG, MemoryManager, VoiceInput]:
    config.data_dir.mkdir(parents=True, exist_ok=True)
    tasks = TaskManager(config.tasks_file, timezone_name=config.timezone_name)
    reminders = ReminderManager(config.reminders_file, timezone_name=config.timezone_name)
    memory = MemoryManager(
        config.history_file,
        config.preferences_file,
        timezone_name=config.timezone_name,
    )
    rag = LocalRAG(
        config.notes_file,
        embedding_model=config.embedding_model,
        timezone_name=config.timezone_name,
        enable_embeddings=not config.use_mock_llm,
    )
    tools = ToolRegistry(tasks=tasks, reminders=reminders, rag=rag, memory=memory)

    if config.use_mock_llm:
        llm = MockLLMClient()
    else:
        llm = OllamaClient(
            model=config.ollama_model,
            base_url=config.ollama_url,
            temperature=config.temperature,
        )

    agent = AgentController(
        llm=llm,
        tools=tools,
        memory=memory,
        rag=rag,
        max_steps=config.max_steps,
    )

    def _notify(rem: dict[str, Any]) -> None:
        print(f"\n[REMINDER DUE] #{rem['id']}: {rem['title']} (scheduled {rem['remind_at']})")

    scheduler = ReminderScheduler(manager=reminders, on_notify=_notify, poll_interval_seconds=15.0)
    voice = VoiceInput(model_size=config.whisper_model)
    return agent, scheduler, rag, memory, voice


def print_help() -> None:
    print(
        "\nCommands:\n"
        "  /voice              Record from microphone, review/edit transcript, then run\n"
        "  /trace              Toggle printing JSON execution trace after each turn\n"
        "  /ingest <path>      Ingest a local text/markdown file into RAG\n"
        "  /history            Show recent conversation history\n"
        "  /prefs              Show saved user preferences\n"
        "  /help               Show this help message\n"
        "  /quit               Exit the assistant\n"
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Local AI Task & Reminder Assistant (CLI)")
    parser.add_argument("--mock", action="store_true", help="Use offline MockLLMClient instead of Ollama")
    parser.add_argument("--model", default=DEFAULT_OLLAMA_MODEL, help="Ollama model name")
    parser.add_argument("--ollama-url", default=DEFAULT_OLLAMA_URL, help="Ollama base URL")
    parser.add_argument("--data-dir", default="data", help="Directory for JSON storage")
    parser.add_argument("--prompt", default=None, help="Run a single prompt and exit")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    config = AppConfig(
        data_dir=Path(args.data_dir),
        ollama_model=args.model,
        ollama_url=args.ollama_url,
        use_mock_llm=args.mock,
    )

    agent, scheduler, rag, memory, voice = build_assistant(config)
    recovered = scheduler.start()

    try:
        if args.prompt is not None:
            result = agent.handle(args.prompt)
            print(result.response)
            print("\nExecution Trace:")
            print(json.dumps(result.trace, indent=2, ensure_ascii=False))
            return 0

        mode = "MOCK LLM" if config.use_mock_llm else f"Ollama ({config.ollama_model})"
        print(f"Local AI Task & Reminder Assistant [{mode}] | Timezone: {config.timezone_name}")
        if recovered["upcoming"]:
            print(f"Recovered {len(recovered['upcoming'])} upcoming pending reminder(s).")
        print("Type your request or /help for commands.\n")

        show_trace = bool(memory.get_preferences().get("show_trace", True))

        while True:
            try:
                user_input = input("You> ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\nGoodbye!")
                break

            if not user_input:
                print("Assistant> Please enter a message or type /help.")
                continue

            if user_input.lower() in {"/quit", "/exit", "quit", "exit"}:
                print("Goodbye!")
                break
            if user_input.lower() == "/help":
                print_help()
                continue
            if user_input.lower() == "/trace":
                show_trace = not show_trace
                memory.set_preference("show_trace", show_trace)
                print(f"Execution trace display: {'ON' if show_trace else 'OFF'}")
                continue
            if user_input.lower() == "/prefs":
                print(json.dumps(memory.get_preferences(), indent=2))
                continue
            if user_input.lower() == "/history":
                for turn in memory.get_recent_history(limit=5):
                    print(f"[{turn['timestamp']}] You: {turn['user']}")
                    print(f"  Assistant: {turn['assistant']}")
                continue
            if user_input.lower().startswith("/ingest "):
                file_path = user_input[len("/ingest ") :].strip()
                res = rag.ingest_text_file(Path(file_path))
                print(res.get("message") or res.get("error"))
                continue
            if user_input.lower() == "/voice":
                print("Recording... speak now.")
                v_res = voice.record_and_transcribe()
                if not v_res.ok:
                    print(f"[Voice unavailable] {v_res.error}")
                    continue
                confirmed = review_transcription(v_res.text)
                if confirmed is None:
                    print("Cancelled voice input.")
                    continue
                user_input = confirmed

            result = agent.handle(user_input)
            print(f"\nAssistant> {result.response}")
            if show_trace:
                print("\n--- Execution Trace ---")
                print(json.dumps(result.trace, indent=2, ensure_ascii=False))
                print("-----------------------\n")
    finally:
        scheduler.stop()

    return 0


if __name__ == "__main__":
    sys.exit(main())

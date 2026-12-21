"""Lightweight localhost web server for the React frontend (zero extra dependencies)."""

from __future__ import annotations

import argparse
import json
import sys
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from assistant.config import AppConfig, DEFAULT_OLLAMA_MODEL, DEFAULT_OLLAMA_URL
from main import build_assistant

WEB_DIR = Path(__file__).parent / "web"


def create_handler(
    agent: Any,
    tasks_mgr: Any,
    reminders_mgr: Any,
    voice_input: Any,
    notifications_queue: list[dict[str, Any]],
    mode_label: str,
    tz_name: str,
):
    class AssistantHTTPHandler(BaseHTTPRequestHandler):
        def _send_json(self, payload: dict[str, Any], status: int = 200) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _send_html(self, html_path: Path) -> None:
            if not html_path.exists():
                self._send_json({"error": "Frontend file not found."}, status=404)
                return
            body = html_path.read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _read_json_body(self) -> dict[str, Any] | None:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                return json.loads(raw.decode("utf-8"))
            except json.JSONDecodeError:
                self._send_json({"error": "Invalid JSON body."}, status=400)
                return None

        def _state_payload(self) -> dict[str, Any]:
            due = list(notifications_queue)
            notifications_queue.clear()
            return {
                "mode": mode_label,
                "timezone": tz_name,
                "tasks": tasks_mgr.list_tasks("all").get("tasks", []),
                "reminders": reminders_mgr.list_reminders("all").get("reminders", []),
                "notifications": due,
            }

        def do_GET(self) -> None:  # noqa: N802
            if self.path in {"/", "/index.html"}:
                self._send_html(WEB_DIR / "index.html")
                return
            if self.path == "/api/state":
                self._send_json(self._state_payload())
                return
            self._send_json({"error": "Not found"}, status=404)

        def do_POST(self) -> None:  # noqa: N802
            data = self._read_json_body()
            if data is None:
                return

            if self.path == "/api/chat":
                prompt = data.get("prompt", "")
                result = agent.handle(prompt)
                payload = self._state_payload()
                payload["response"] = result.response
                payload["trace"] = result.trace
                self._send_json(payload)
                return

            if self.path == "/api/voice":
                duration = int(data.get("duration", 5))
                v_res = voice_input.record_and_transcribe(duration_seconds=duration)
                self._send_json(
                    {
                        "ok": v_res.ok,
                        "text": v_res.text,
                        "error": v_res.error,
                    }
                )
                return

            if self.path == "/api/tasks/complete":
                res = tasks_mgr.complete_task(task_id=data.get("task_id"))
                payload = self._state_payload()
                payload["result"] = res
                self._send_json(payload)
                return

            if self.path == "/api/tasks/delete":
                res = tasks_mgr.delete_task(task_id=data.get("task_id"))
                payload = self._state_payload()
                payload["result"] = res
                self._send_json(payload)
                return

            if self.path == "/api/reminders/complete":
                res = reminders_mgr.complete_reminder(reminder_id=data.get("reminder_id"))
                payload = self._state_payload()
                payload["result"] = res
                self._send_json(payload)
                return

            if self.path == "/api/reminders/delete":
                res = reminders_mgr.delete_reminder(reminder_id=data.get("reminder_id"))
                payload = self._state_payload()
                payload["result"] = res
                self._send_json(payload)
                return

            self._send_json({"error": "Not found"}, status=404)

        def log_message(self, format: str, *args: Any) -> None:
            return

    return AssistantHTTPHandler


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Localhost Web Server for Task & Reminder Assistant")
    parser.add_argument("--mock", action="store_true", help="Use offline MockLLMClient instead of Ollama")
    parser.add_argument("--model", default=DEFAULT_OLLAMA_MODEL, help="Ollama model name")
    parser.add_argument("--ollama-url", default=DEFAULT_OLLAMA_URL, help="Ollama base URL")
    parser.add_argument("--data-dir", default="data", help="Directory for JSON storage")
    parser.add_argument("--host", default="127.0.0.1", help="Host to bind")
    parser.add_argument("--port", type=int, default=8000, help="Port to bind")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    config = AppConfig(
        data_dir=Path(args.data_dir),
        ollama_model=args.model,
        ollama_url=args.ollama_url,
        use_mock_llm=args.mock,
    )
    agent, scheduler, _rag, _memory, voice = build_assistant(config)

    notifications_queue: list[dict[str, Any]] = []
    orig_notify = scheduler.on_notify

    def _web_notify(rem: dict[str, Any]) -> None:
        notifications_queue.append(rem)
        orig_notify(rem)

    scheduler.on_notify = _web_notify
    scheduler.start()
    mode_label = "MOCK LLM" if config.use_mock_llm else f"Ollama ({config.ollama_model})"

    handler = create_handler(
        agent=agent,
        tasks_mgr=agent.tools.tasks,
        reminders_mgr=agent.tools.reminders,
        voice_input=voice,
        notifications_queue=notifications_queue,
        mode_label=mode_label,
        tz_name=config.timezone_name,
    )
    server = ThreadingHTTPServer((args.host, args.port), handler)
    print(f"Web UI running at http://{args.host}:{args.port} [{mode_label}] (Press Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down web server...")
    finally:
        server.server_close()
        scheduler.stop()
    return 0


if __name__ == "__main__":
    sys.exit(main())

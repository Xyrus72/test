# Local AI Task & Reminder Assistant

A lightweight, fully local AI Task & Reminder Assistant built in Python — no cloud AI APIs or API keys required.

## Stack
- **LLM**: Local [Ollama](https://ollama.com/) (`qwen2.5:1.5b-instruct`, `temperature=0`) + deterministic offline `--mock` mode
- **Speech-to-Text**: Faster-Whisper + `sounddevice` (with transcript review/editing before execution)
- **RAG**: Sentence Transformers + FAISS over past conversations, notes, and ingested documents (with automatic offline lexical fallback)
- **Storage**: Atomic local JSON files with automatic corruption backup & recovery
- **Timezone**: `Asia/Dhaka` (strictly resolved and validated in Python, never by the LLM)
- **Interface**: Interactive CLI

## Project Structure
```text
local_task_assistant/
├── main.py                       # CLI entry point
├── requirements.txt              # Python dependencies
├── README.md
├── assistant/
│   ├── config.py                 # App defaults (Asia/Dhaka, qwen2.5:1.5b-instruct, max_steps=4)
│   ├── storage.py                # Atomic JSON persistence + corrupted file recovery
│   ├── datetime_utils.py         # Deterministic Python date/time parser & validator
│   ├── tasks.py                  # Add, list, complete, delete tasks + duplicate/ambiguity checks
│   ├── reminders.py              # CRUD reminders, background notifier, restart recovery
│   ├── voice.py                  # Faster-Whisper STT + transcript review/edit prompt
│   ├── rag.py                    # Local RAG (Sentence Transformers + FAISS + lexical fallback)
│   ├── memory.py                 # Conversation history and user preferences
│   ├── tools.py                  # Validated tool registry & safe execution wrapper
│   ├── llm.py                    # OllamaClient (native tools + JSON fallback) & MockLLMClient
│   └── agent.py                  # Bounded agent loop (max_steps=4), trace, false-success guard
└── tests/
    ├── test_tasks.py
    ├── test_reminders.py
    ├── test_voice_rag_memory.py
    └── test_agent_and_hardening.py
```

## Setup & Run

### 1. Install dependencies
```bash
pip install -r requirements.txt
```
*(Minimal mode for `--mock` or Ollama-only without voice/FAISS only needs `requests`, `tzdata`, and `pytest`.)*

### 2. Run the Web UI (React on localhost)
```bash
python web_server.py --mock        # Opens on http://127.0.0.1:8000
# Or with local Ollama:
python web_server.py
```

### 3. Run the CLI with Offline Mock LLM (no Ollama required)
```bash
python main.py --mock
```
Or run a single prompt:
```bash
python main.py --mock --prompt "Remind me to review the PR at 4 PM and list my current tasks"
```

### 3. Run with Local Ollama (`qwen2.5:1.5b-instruct`)
```bash
ollama pull qwen2.5:1.5b-instruct
ollama serve
python main.py
```

### 4. Run Tests
```bash
python -m pytest -v
```

## Sample Input & Output

**Input:**
```text
You> Remind me to review the PR at 4 PM and list my current tasks
```

**Output:**
```text
Assistant> Added reminder #1: 'review the PR' at 2026-12-21 04:00 PM +06
You have no tasks right now.

--- Execution Trace ---
{
  "prompt": "Remind me to review the PR at 4 PM and list my current tasks",
  "steps": [
    {
      "step": 1,
      "type": "tool_calls",
      "used_json_fallback": false,
      "calls": [
        {
          "tool": "add_reminder",
          "arguments": {
            "title": "review the PR",
            "remind_at": "4 PM"
          },
          "result": {
            "ok": true,
            "reminder": {
              "id": 1,
              "title": "review the PR",
              "remind_at": "2026-12-21T16:00:00+06:00",
              "status": "pending",
              "notified": false
            },
            "message": "Added reminder #1: 'review the PR' at 2026-12-21 04:00 PM +06"
          }
        },
        {
          "tool": "list_tasks",
          "arguments": {
            "status": "all"
          },
          "result": {
            "ok": true,
            "count": 0,
            "tasks": [],
            "message": "No tasks found."
          }
        }
      ]
    },
    {
      "step": 2,
      "type": "final_response",
      "content": "Added reminder #1: 'review the PR' at 2026-12-21 04:00 PM +06\nYou have no tasks right now."
    }
  ],
  "final_answer": "Added reminder #1: 'review the PR' at 2026-12-21 04:00 PM +06\nYou have no tasks right now."
}
-----------------------
```

## Design Assumptions
1. **Strict Source of Truth**: Tasks (`tasks.json`) and Reminders (`reminders.json`) are always read/written directly via validated Python tools. RAG (`notes.json`) is strictly for past conversations, notes, and ingested documents.
2. **Deterministic Date/Time Parsing**: The LLM only extracts the user's raw time phrase; `assistant/datetime_utils.py` parses and validates it in `Asia/Dhaka`, rejecting past or invalid dates and asking for clarification when time or AM/PM is missing.
3. **Graceful Degradation**: If Ollama is offline, a microphone is missing, optional ML packages aren't installed, or a JSON file is corrupted, the assistant recovers cleanly without crashing or losing user input.

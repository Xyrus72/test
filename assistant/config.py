"""Configuration defaults for the Local Task & Reminder Assistant."""

from dataclasses import dataclass
from pathlib import Path
from zoneinfo import ZoneInfo

DEFAULT_TIMEZONE = "Asia/Dhaka"
DEFAULT_OLLAMA_URL = "http://localhost:11434"
DEFAULT_OLLAMA_MODEL = "qwen2.5:1.5b-instruct"
DEFAULT_MAX_STEPS = 4
DEFAULT_TEMPERATURE = 0.0
DEFAULT_WHISPER_MODEL = "base"
DEFAULT_EMBEDDING_MODEL = "all-MiniLM-L6-v2"


@dataclass
class AppConfig:
    data_dir: Path = Path("data")
    timezone_name: str = DEFAULT_TIMEZONE
    ollama_url: str = DEFAULT_OLLAMA_URL
    ollama_model: str = DEFAULT_OLLAMA_MODEL
    max_steps: int = DEFAULT_MAX_STEPS
    temperature: float = DEFAULT_TEMPERATURE
    use_mock_llm: bool = False
    whisper_model: str = DEFAULT_WHISPER_MODEL
    embedding_model: str = DEFAULT_EMBEDDING_MODEL

    @property
    def tz(self) -> ZoneInfo:
        return ZoneInfo(self.timezone_name)

    @property
    def tasks_file(self) -> Path:
        return self.data_dir / "tasks.json"

    @property
    def reminders_file(self) -> Path:
        return self.data_dir / "reminders.json"

    @property
    def history_file(self) -> Path:
        return self.data_dir / "history.json"

    @property
    def preferences_file(self) -> Path:
        return self.data_dir / "preferences.json"

    @property
    def notes_file(self) -> Path:
        return self.data_dir / "notes.json"

"""Phase 3-5 tests: Voice review/fallback, Local RAG, and Memory."""

from pathlib import Path

from assistant.memory import MemoryManager
from assistant.rag import LocalRAG
from assistant.voice import VoiceInput, review_transcription


def test_voice_transcription_review_edit_and_cancel() -> None:
    # Accept as-is
    out_same = review_transcription("Add task buy milk", input_fn=lambda _: "", print_fn=lambda _: None)
    assert out_same == "Add task buy milk"

    # Edit before running
    out_edit = review_transcription(
        "Add task buy milk", input_fn=lambda _: "Add task buy oat milk", print_fn=lambda _: None
    )
    assert out_edit == "Add task buy oat milk"

    # Cancel
    out_cancel = review_transcription("Add task buy milk", input_fn=lambda _: "c", print_fn=lambda _: None)
    assert out_cancel is None

    # Availability check never crashes even without mic/deps
    voice = VoiceInput()
    ok, msg = voice.is_available()
    assert isinstance(ok, bool)
    assert isinstance(msg, str) and len(msg) > 0


def test_rag_add_ingest_and_search(tmp_path: Path) -> None:
    rag = LocalRAG(tmp_path / "notes.json", enable_embeddings=False)
    assert rag.add_document("Project Alpha uses PostgreSQL and Redis.", source="note", title="Arch")["ok"] is True

    doc_file = tmp_path / "meeting.txt"
    doc_file.write_text("Discussed Q4 launch timeline and QA checklist.", encoding="utf-8")
    assert rag.ingest_text_file(doc_file)["ok"] is True

    res = rag.search("PostgreSQL database", top_k=2)
    assert res["ok"] is True
    assert len(res["results"]) >= 1
    assert "PostgreSQL" in res["results"][0]["text"]


def test_memory_history_and_preferences(tmp_path: Path) -> None:
    mem = MemoryManager(tmp_path / "history.json", tmp_path / "prefs.json")
    mem.add_turn("Hello", "Hi there!", trace={"steps": []})
    recent = mem.get_recent_history(limit=5)
    assert len(recent) == 1
    assert recent[0]["user"] == "Hello"

    pref_res = mem.set_preference("user_name", "Rafsan")
    assert pref_res["ok"] is True
    assert mem.get_preferences()["user_name"] == "Rafsan"

"""Phase 1 tests: JSON storage recovery and TaskManager."""

from pathlib import Path

from assistant.tasks import TaskManager


def test_add_list_complete_delete_tasks(tmp_path: Path) -> None:
    manager = TaskManager(tmp_path / "tasks.json")

    res1 = manager.add_task("Review pull request")
    assert res1["ok"] is True
    assert res1["task"]["id"] == 1

    res2 = manager.add_task("Write unit tests")
    assert res2["ok"] is True
    assert res2["task"]["id"] == 2

    listed = manager.list_tasks()
    assert listed["ok"] is True
    assert listed["count"] == 2

    completed = manager.complete_task(task_id=1)
    assert completed["ok"] is True
    assert completed["task"]["status"] == "completed"

    pending = manager.list_tasks(status="pending")
    assert pending["count"] == 1
    assert pending["tasks"][0]["id"] == 2

    deleted = manager.delete_task(title="Write unit tests")
    assert deleted["ok"] is True
    assert manager.list_tasks()["count"] == 1


def test_task_validation_duplicates_and_ambiguity(tmp_path: Path) -> None:
    manager = TaskManager(tmp_path / "tasks.json")

    empty = manager.add_task("   ")
    assert empty["ok"] is False
    assert empty["needs_clarification"] is True

    assert manager.add_task("Review PR")["ok"] is True
    dup = manager.add_task("review pr")
    assert dup["ok"] is False
    assert dup["duplicate"] is True

    assert manager.add_task("Review design doc")["ok"] is True
    ambiguous = manager.complete_task(title="Review")
    assert ambiguous["ok"] is False
    assert ambiguous["needs_clarification"] is True
    assert len(ambiguous["matches"]) == 2


def test_corrupted_tasks_json_recovers_cleanly(tmp_path: Path) -> None:
    tasks_file = tmp_path / "tasks.json"
    tasks_file.write_text("{broken json", encoding="utf-8")

    manager = TaskManager(tasks_file)
    listed = manager.list_tasks()
    assert listed["ok"] is True
    assert listed["count"] == 0
    assert manager.store.last_recovery_warning is not None
    backups = list(tmp_path.glob("tasks.json.corrupt.*"))
    assert len(backups) == 1

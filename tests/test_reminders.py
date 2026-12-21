"""Phase 2 tests: DateTime resolution, ReminderManager, notifications, and recovery."""

from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

from assistant.datetime_utils import resolve_datetime
from assistant.reminders import ReminderManager

TZ = ZoneInfo("Asia/Dhaka")
FIXED_NOW = datetime(2026, 12, 21, 15, 0, 0, tzinfo=TZ)


def test_datetime_validation_rules() -> None:
    # Valid future time
    ok = resolve_datetime("4 PM", now=FIXED_NOW)
    assert ok.ok is True
    assert ok.dt == datetime(2026, 12, 21, 16, 0, 0, tzinfo=TZ)

    # Ambiguous AM/PM
    ambig = resolve_datetime("at 4", now=FIXED_NOW)
    assert ambig.ok is False
    assert ambig.needs_clarification is True

    # Missing time on date
    missing_time = resolve_datetime("tomorrow", now=FIXED_NOW)
    assert missing_time.ok is False
    assert missing_time.needs_clarification is True

    # Past time rejected
    past = resolve_datetime("2 PM", now=FIXED_NOW)
    assert past.ok is False
    assert "past" in (past.error or "").lower()

    # Invalid calendar date rejected
    invalid = resolve_datetime("2026-02-30 16:00", now=FIXED_NOW)
    assert invalid.ok is False
    assert "invalid" in (invalid.error or "").lower()


def test_reminder_crud_duplicates_and_ambiguity(tmp_path: Path) -> None:
    mgr = ReminderManager(tmp_path / "reminders.json", clock=lambda: FIXED_NOW)

    r1 = mgr.add_reminder("Review PR", "4 PM")
    assert r1["ok"] is True

    # Duplicate rejected
    dup = mgr.add_reminder("review pr", "4:00 PM")
    assert dup["ok"] is False
    assert dup["duplicate"] is True

    # Update reminder
    upd = mgr.update_reminder(reminder_id=1, new_remind_at="5 PM")
    assert upd["ok"] is True
    assert "17:00:00" in upd["reminder"]["remind_at"]

    # Ambiguous match
    assert mgr.add_reminder("Review design", "6 PM")["ok"] is True
    ambig = mgr.complete_reminder(title="Review")
    assert ambig["ok"] is False
    assert ambig["needs_clarification"] is True

    # Complete & delete
    assert mgr.complete_reminder(reminder_id=1)["ok"] is True
    assert mgr.delete_reminder(reminder_id=2)["ok"] is True
    assert len(mgr.list_reminders(status="pending")["reminders"]) == 0


def test_reminder_notifications_and_restart_recovery(tmp_path: Path) -> None:
    reminders_file = tmp_path / "reminders.json"
    current = [FIXED_NOW]

    mgr1 = ReminderManager(reminders_file, clock=lambda: current[0])
    assert mgr1.add_reminder("Standup", "in 15 minutes")["ok"] is True
    assert mgr1.add_reminder("Deploy", "in 2 hours")["ok"] is True

    # Simulate restart 30 minutes later
    current[0] = FIXED_NOW + timedelta(minutes=30)
    mgr2 = ReminderManager(reminders_file, clock=lambda: current[0])
    recovered = mgr2.recover_pending_on_startup()

    assert len(recovered["overdue"]) == 1
    assert recovered["overdue"][0]["title"] == "Standup"
    assert len(recovered["upcoming"]) == 1
    assert recovered["upcoming"][0]["title"] == "Deploy"

    # Checking again should not re-notify the same reminder
    assert mgr2.check_due_reminders() == []

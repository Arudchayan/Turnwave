import pytest

from benchmarks import jarvis_task


def test_scope_change_rejects_late_result_and_old_brief(tmp_path):
    path = tmp_path / "task.json"
    task = jarvis_task.ResearchTask.create(path, "Compare all studies")
    old = task.begin_work("Fetch the first study")
    task.revise("Only compare controlled studies")
    assert task.current["scope"] == "Only compare controlled studies"
    assert task.accept_result(old, {"source": "excluded"}) is False
    assert task.publish_brief(old.revision, "Old conclusions", [old.work_id]) is False

    verified = task.begin_work("Fetch controlled study")
    assert task.accept_result(verified, {"source": "controlled", "excerpt": "Recorded evidence"})
    assert task.accept_result(verified, {"source": "late duplicate"}) is False
    assert task.publish_brief(verified.revision, "The controlled study found a difference.", [verified.work_id])
    restored = jarvis_task.ResearchTask(path)
    assert restored.current["status"] == "completed"
    assert restored.current["brief"]["work_ids"] == [verified.work_id]
    assert restored.state["revisions"][0]["work"][old.work_id]["result"] is None


def test_cancellation_survives_reopen(tmp_path):
    path = tmp_path / "task.json"
    task = jarvis_task.ResearchTask.create(path, "Investigate power use")
    ticket = task.begin_work("Read logs")
    assert task.cancel()
    restored = jarvis_task.ResearchTask(path)
    assert restored.current["status"] == "cancelled"
    assert restored.accept_result(ticket, {"log": "old"}) is False
    assert restored.publish_brief(ticket.revision, "Late result", [ticket.work_id]) is False
    with pytest.raises(ValueError, match="inactive"):
        restored.begin_work("Read more")


def test_failed_write_retains_last_checkpoint_and_in_memory_state(tmp_path, monkeypatch):
    path = tmp_path / "task.json"
    task = jarvis_task.ResearchTask.create(path, "Original")
    original = path.read_bytes()

    def disk_error(path, data):
        raise OSError("disk failed")

    monkeypatch.setattr(jarvis_task, "_write_atomic", disk_error)
    with pytest.raises(OSError):
        task.revise("New question")
    assert task.current["scope"] == "Original"
    assert path.read_bytes() == original


def test_brief_cannot_use_pending_or_other_task_evidence(tmp_path):
    a = jarvis_task.ResearchTask.create(tmp_path / "a.json", "Question A")
    b = jarvis_task.ResearchTask.create(tmp_path / "b.json", "Question B")
    ticket = a.begin_work("Read document")
    assert b.accept_result(ticket, "Other task") is False
    with pytest.raises(ValueError, match="accepted evidence"):
        a.publish_brief(a.revision, "Not supported yet", [ticket.work_id])
    with pytest.raises(FileExistsError):
        jarvis_task.ResearchTask.create(tmp_path / "a.json", "Do not overwrite")


def test_failed_lookup_cannot_be_accepted_or_used_as_evidence(tmp_path):
    path = tmp_path / "task.json"
    task = jarvis_task.ResearchTask.create(path, "Inspect the source")
    ticket = task.begin_work("Fetch one document")
    assert task.fail_work(ticket, "timed out")
    assert not task.fail_work(ticket, "duplicate timeout")

    restored = jarvis_task.ResearchTask(path)
    work = restored.current["work"][ticket.work_id]
    assert work["status"] == "failed" and work["result"] == {"reason": "timed out"}
    assert not restored.accept_result(ticket, "late result")
    with pytest.raises(ValueError, match="accepted evidence"):
        restored.publish_brief(ticket.revision, "A claim", [ticket.work_id])


@pytest.mark.parametrize("change", ["revise", "cancel", "fail"])
def test_stale_checkpoint_cannot_overwrite_later_transition(tmp_path, change):
    path = tmp_path / "task.json"
    task = jarvis_task.ResearchTask.create(path, "Original scope")
    ticket = task.begin_work("Read original source")
    stale = jarvis_task.ResearchTask(path)
    if change == "revise":
        task.revise("Corrected scope")
    elif change == "cancel":
        assert task.cancel()
    else:
        assert task.fail_work(ticket, "timed out")
    committed = path.read_bytes()
    assert stale.accept_result(ticket, "Old evidence") is False
    assert path.read_bytes() == committed

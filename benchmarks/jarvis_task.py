"""Offline task-revision contract for the JARVIS research workflow."""

from copy import deepcopy
from dataclasses import dataclass
import json
from pathlib import Path
from uuid import uuid4

from benchmarks.voice_reliability import _encoded, _write_atomic

SCHEMA = "turnwave.jarvis_task.v1"


@dataclass(frozen=True)
class WorkTicket:
    task_id: str
    revision: int
    work_id: str


class ResearchTask:
    """One coordinator writes the checkpoint; workers return revisioned results."""

    def __init__(self, path):
        self.path = Path(path)
        self.state = json.loads(self.path.read_bytes())
        if self.state.get("schema") != SCHEMA:
            raise ValueError("Unsupported research task checkpoint")

    @classmethod
    def create(cls, path, scope):
        """Create an exclusive local task checkpoint."""
        scope = _nonblank(scope, "Research scope")
        initial = {
            "schema": SCHEMA,
            "task_id": uuid4().hex,
            "revisions": [{"number": 1, "scope": scope, "status": "active", "work": {}, "brief": None}],
        }
        with Path(path).open("xb") as stream:
            stream.write(_encoded(initial))
        return cls(path)

    @property
    def revision(self):
        return self.state["revisions"][-1]["number"]

    @property
    def current(self):
        """Return a copy with the active scope and only its own work."""
        return deepcopy(self.state["revisions"][-1])

    def _transition(self, change):
        next_state = deepcopy(self.state)
        change(next_state["revisions"])
        _write_atomic(self.path, _encoded(next_state))
        self.state = next_state

    def revise(self, scope):
        scope = _nonblank(scope, "Research scope")

        def replace(revisions):
            previous = revisions[-1]
            if previous["status"] == "active":
                previous["status"] = "superseded"
            revisions.append({"number": previous["number"] + 1, "scope": scope,
                              "status": "active", "work": {}, "brief": None})

        self._transition(replace)

    def cancel(self):
        if self.current["status"] != "active":
            return False
        self._transition(lambda revisions: revisions[-1].update(status="cancelled"))
        return True

    def begin_work(self, purpose):
        purpose = _nonblank(purpose, "Work purpose")
        if self.current["status"] != "active":
            raise ValueError("Cannot start work on an inactive task")
        ticket = WorkTicket(self.state["task_id"], self.revision, uuid4().hex)
        self._transition(lambda revisions: revisions[-1]["work"].update({
            ticket.work_id: {"purpose": purpose, "status": "pending", "result": None},
        }))
        return ticket

    def accept_result(self, ticket, result):
        return self._finish_work(ticket, status="accepted", result=result)

    def fail_work(self, ticket, reason):
        """Close one pending lookup without making it eligible as evidence."""
        reason = _nonblank(reason, "Failure reason")
        return self._finish_work(ticket, status="failed", result={"reason": reason})

    def _finish_work(self, ticket, *, status, result):
        revision = self.current
        entry = revision["work"].get(ticket.work_id)
        if (ticket.task_id != self.state["task_id"] or ticket.revision != self.revision
                or revision["status"] != "active" or entry is None or entry["status"] != "pending"):
            return False
        self._transition(lambda revisions: revisions[-1]["work"][ticket.work_id].update(
            status=status, result=result,
        ))
        return True

    def publish_brief(self, revision, text, evidence_work_ids):
        """Bind a brief to accepted work from exactly the scope it was written for."""
        current = self.current
        if revision != self.revision or current["status"] != "active":
            return False
        text = _nonblank(text, "Brief")
        referenced = list(dict.fromkeys(evidence_work_ids))
        if not referenced or any(
            current["work"].get(work_id, {}).get("status") != "accepted" for work_id in referenced
        ):
            raise ValueError("Brief requires accepted evidence from the current revision")

        def publish(revisions):
            revisions[-1].update(status="completed", brief={"text": text, "work_ids": referenced})

        self._transition(publish)
        return True


def _nonblank(text, label):
    if not isinstance(text, str) or not text.strip():
        raise ValueError(f"{label} must not be blank")
    return text.strip()

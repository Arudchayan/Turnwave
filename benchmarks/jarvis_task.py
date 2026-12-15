"""Offline task-revision contract for the JARVIS research workflow."""

from copy import deepcopy
from dataclasses import dataclass
import json
from pathlib import Path
from threading import Lock
from uuid import uuid4

from benchmarks.voice_reliability import _encoded, _write_atomic

SCHEMA = "turnwave.jarvis_task.v1"
_checkpoint_lock = Lock()


@dataclass(frozen=True)
class WorkTicket:
    task_id: str
    revision: int
    work_id: str


class ResearchTask:
    """One coordinator process writes checkpoints; workers return revisioned results."""

    def __init__(self, path):
        self.path = Path(path)
        self._snapshot = self.path.read_bytes()
        self.state = json.loads(self._snapshot)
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

    def _transition(self, expected, change):
        with _checkpoint_lock:
            if self.state is not expected or self.path.read_bytes() != self._snapshot:
                return False
            next_state = deepcopy(expected)
            change(next_state["revisions"])
            data = _encoded(next_state)
            _write_atomic(self.path, data)
            self.state = next_state
            self._snapshot = data
        return True

    def revise(self, scope):
        scope = _nonblank(scope, "Research scope")
        state = self.state

        def replace(revisions):
            previous = revisions[-1]
            if previous["status"] == "active":
                previous["status"] = "superseded"
            revisions.append({"number": previous["number"] + 1, "scope": scope,
                              "status": "active", "work": {}, "brief": None})

        if not self._transition(state, replace):
            raise RuntimeError("Research checkpoint changed; reopen it before revising")

    def cancel(self):
        state = self.state
        if state["revisions"][-1]["status"] != "active":
            return False
        return self._transition(state, lambda revisions: revisions[-1].update(status="cancelled"))

    def begin_work(self, purpose):
        purpose = _nonblank(purpose, "Work purpose")
        state = self.state
        revision = state["revisions"][-1]
        if revision["status"] != "active":
            raise ValueError("Cannot start work on an inactive task")
        ticket = WorkTicket(state["task_id"], revision["number"], uuid4().hex)

        def add(revisions):
            revisions[-1]["work"][ticket.work_id] = {"purpose": purpose, "status": "pending", "result": None}

        if not self._transition(state, add):
            raise RuntimeError("Research checkpoint changed; reopen it before starting work")
        return ticket

    def accept_result(self, ticket, result):
        return self._finish_work(ticket, status="accepted", result=result)

    def fail_work(self, ticket, reason):
        """Close one pending lookup without making it eligible as evidence."""
        reason = _nonblank(reason, "Failure reason")
        return self._finish_work(ticket, status="failed", result={"reason": reason})

    def _finish_work(self, ticket, *, status, result):
        state = self.state
        revision = state["revisions"][-1]
        entry = revision["work"].get(ticket.work_id)
        if (ticket.task_id != state["task_id"] or ticket.revision != revision["number"]
                or revision["status"] != "active" or entry is None or entry["status"] != "pending"):
            return False
        return self._transition(state, lambda revisions: revisions[-1]["work"][ticket.work_id].update(
            status=status, result=deepcopy(result),
        ))

    def publish_brief(self, revision, text, evidence_work_ids, *, details=None):
        """Bind a brief to accepted work from exactly the scope it was written for."""
        state = self.state
        current = state["revisions"][-1]
        if revision != current["number"] or current["status"] != "active":
            return False
        text = _nonblank(text, "Brief")
        referenced = list(dict.fromkeys(evidence_work_ids))
        if not referenced or any(
            current["work"].get(work_id, {}).get("status") != "accepted" for work_id in referenced
        ):
            raise ValueError("Brief requires accepted evidence from the current revision")

        brief = {"text": text, "work_ids": referenced}
        if details is not None:
            brief["details"] = deepcopy(details)

        return self._transition(state, lambda revisions: revisions[-1].update(status="completed", brief=brief))


def _nonblank(text, label):
    if not isinstance(text, str) or not text.strip():
        raise ValueError(f"{label} must not be blank")
    return text.strip()

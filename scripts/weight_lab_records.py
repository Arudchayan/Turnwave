"""Plain JSON study records: immutable plans, append-only runs, separate notes."""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import re
import threading
import uuid

from scripts.weight_lab_directions import content_hash, validate_protocol


def timestamp():
    return datetime.now(timezone.utc).isoformat()


class StudyStore:
    def __init__(self, directory):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()

    def _path(self, identifier):
        if not isinstance(identifier, str) or not re.fullmatch(r"[a-f0-9]{32}", identifier):
            raise ValueError("Invalid study identifier")
        return self.directory / (identifier + ".json")

    def _write(self, record):
        path = self._path(record["id"])
        temporary = path.with_suffix(".pending")
        temporary.write_text(json.dumps(record, indent=2, allow_nan=False), encoding="utf-8")
        temporary.replace(path)

    def read(self, identifier):
        with self.lock:
            record = json.loads(self._path(identifier).read_text(encoding="utf-8"))
            if content_hash(record["protocol"]) != record["protocol_sha256"]:
                raise ValueError("Study protocol hash does not match; do not trust this record")
            return record

    def create(self, value):
        protocol = validate_protocol(value)
        record = {
            "id": uuid.uuid4().hex,
            "created_at": timestamp(),
            "protocol": protocol,
            "protocol_sha256": content_hash(protocol),
            "runs": [],
            "notes": [],
            "status": "planned",
        }
        with self.lock:
            self._write(record)
        return record

    def list(self):
        records = []
        with self.lock:
            for path in self.directory.glob("*.json"):
                try:
                    record = self.read(path.stem)
                    records.append({
                        "id": record["id"],
                        "title": record["protocol"]["title"],
                        "created_at": record["created_at"],
                        "status": record["status"],
                        "runs": len(record["runs"]),
                    })
                except (ValueError, KeyError, TypeError, OSError):
                    continue
        return sorted(records, key=lambda record: record["created_at"], reverse=True)

    def recover_interrupted(self):
        with self.lock:
            for item in self.list():
                record = self.read(item["id"])
                changed = False
                for run in record["runs"]:
                    if run["status"] in {"queued", "running"}:
                        run.update(status="interrupted", message="Server restarted before a completed report was recorded",
                                   finished_at=timestamp())
                        changed = True
                if changed:
                    record["status"] = "interrupted"
                    self._write(record)

    def begin_run(self, identifier, run_id, phase):
        if phase not in {"discovery", "confirmation"}:
            raise ValueError("Choose discovery or confirmation")
        with self.lock:
            record = self.read(identifier)
            completed_discovery = [run for run in record["runs"]
                                   if run["phase"] == "discovery" and run["status"] == "done"]
            if phase == "confirmation" and not completed_discovery:
                raise ValueError("Complete discovery before running the reserved confirmation and control cases")
            if any(run["status"] in {"queued", "running"} for run in record["runs"]):
                raise ValueError("This study already has an active run")
            # Never hide reruns or failed/negative results.
            run = {"id": run_id, "phase": phase, "status": "queued", "created_at": timestamp()}
            record["runs"].append(run)
            record["status"] = "queued"
            self._write(record)
            return record

    def update_run(self, identifier, run_id, **changes):
        with self.lock:
            record = self.read(identifier)
            run = next((run for run in record["runs"] if run["id"] == run_id), None)
            if run is None:
                raise ValueError("Unknown study run")
            run.update(changes)
            record["status"] = changes.get("status", run["status"])
            if run["status"] in {"done", "error", "cancelled"}:
                run["finished_at"] = timestamp()
            self._write(record)

    def add_note(self, identifier, run_id, text):
        if not isinstance(text, str) or not text.strip() or len(text) > 2000:
            raise ValueError("A note must contain 1 to 2000 characters")
        with self.lock:
            record = self.read(identifier)
            if not any(run["id"] == run_id and run["status"] == "done" for run in record["runs"]):
                raise ValueError("Attach interpretation notes to a completed run")
            record["notes"].append({
                "run_id": run_id,
                "text": text.strip(),
                "created_at": timestamp(),
                "evidence_level": "researcher_hypothesis_not_certified",
            })
            self._write(record)
            return record

"""Scripted JARVIS research rehearsal using fictional, frozen documents."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

from benchmarks.jarvis_citations import audit
from benchmarks.jarvis_task import ResearchTask
from benchmarks.voice_reliability import _encoded, _write_atomic

SCHEMA = "turnwave.jarvis_simulation.v1"
CORPUS = {
    "controlled": "In a controlled trial, the inspection took 12 minutes.",
    "uncontrolled": "In an uncontrolled trial, the inspection took 8 minutes.",
}
OPEN_SCOPE = "Compare both inspection trials."
REVISED_SCOPE = "Correction: use only the controlled inspection trial."


def _write(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False)
        stream.write("\n")


class Rehearsal:
    """Inject ordered events; ticks show order only and are not timings."""

    def __init__(self, directory, sources, scope=OPEN_SCOPE):
        self.directory = directory
        directory.mkdir()
        self.sources = sources
        self.task = ResearchTask.create(directory / "task.json", scope)
        self.events = []
        self.mark("user_request_transcript", text=scope)

    def mark(self, kind, **details):
        self.events.append({
            "tick": len(self.events), "kind": kind, "revision": self.task.revision, **details,
        })

    def reopen(self):
        self.task = ResearchTask(self.task.path)
        self.mark("checkpoint_reopened", status=self.task.current["status"])
        saved = self.task.current["brief"]
        if saved and "details" in saved:
            self._export_brief()

    def _export_brief(self):
        saved = self.task.current["brief"]
        export = self.directory / "brief.json"
        data = _encoded({**saved["details"], "text": saved["text"]})
        try:
            if export.read_bytes() == data:
                return
        except FileNotFoundError:
            pass
        _write_atomic(export, data)

    def lookup(self, source_id):
        ticket = self.task.begin_work(f"Read fixture: {source_id}")
        self.mark("lookup_started", source_id=source_id, work_id=ticket.work_id)
        return ticket

    def deliver(self, ticket, source_id):
        document = self.sources[source_id].read_text(encoding="utf-8")
        result = {"source_id": source_id, "sha256": sha256(document.encode()).hexdigest(),
                  "text": document}
        accepted = self.task.accept_result(ticket, result)
        self.mark("lookup_returned", source_id=source_id, work_id=ticket.work_id,
                  work_revision=ticket.revision, accepted=accepted)
        return accepted

    def brief(self, tickets, *, wrong_quote=False):
        """Build and audit a scripted report from accepted current-revision work."""
        current = self.task.current
        work_ids = [ticket.work_id for ticket in tickets]
        entries = [current["work"].get(work_id, {}) for work_id in work_ids]
        if any(entry.get("status") != "accepted" for entry in entries):
            raise ValueError("Brief can only use accepted lookups")
        documents, claims, links = {}, [], []
        paragraphs = []
        position = 0
        for index, entry in enumerate(entries, 1):
            result = entry["result"]
            source_id = result["source_id"]
            document = self.sources[source_id].read_text(encoding="utf-8")
            documents[source_id] = document
            sentence = result["text"]
            end = position + len(sentence)
            claim_id = f"claim-{index}"
            claims.append({"id": claim_id, "span": [position, end]})
            links.append({"id": f"link-{index}", "claim_id": claim_id, "source_id": source_id,
                          "snapshot_sha256": result["sha256"], "span": [0, len(sentence)],
                          "quote": sentence + " Extra." if wrong_quote else sentence})
            paragraphs.append(sentence)
            position = end + 1
        text = "\n".join(paragraphs)
        review = audit(text, claims, documents, links)
        valid = (not review["structural_failures"] and review["eligible_claims"] > 0
                 and review["anchor_coverage"]["count"] == review["eligible_claims"])
        self.mark("citation_audited", passed=valid, structural_failures=review["structural_failures"])
        if not valid:
            return False
        brief = {"origin": "scripted_simulation", "revision": self.task.revision, "scope": current["scope"],
                 "claims": claims, "source_links": links, "citation_audit": review,
                 "spoken_summary_text": paragraphs[0]}
        if not self.task.publish_brief(current["number"], text, work_ids, details=brief):
            return False
        self._export_brief()
        self.mark("brief_saved", sources=list(documents))
        return True

    def finish(self, checks):
        trace = {"origin": "scripted_simulation", "events": self.events, "checks": checks}
        _write(self.directory / "trace.json", trace)
        return {"scenario": self.directory.name, "passed": all(checks.values()), "checks": checks}


def _baseline(root, sources):
    run = Rehearsal(root / "research_and_reopen", sources)
    first = run.lookup("controlled")
    second = run.lookup("uncontrolled")
    returned = run.deliver(first, "controlled") and run.deliver(second, "uncontrolled")
    saved = run.brief([first, second])
    run.reopen()
    brief = run.task.current["brief"]
    return run.finish({
        "lookups_accepted": returned, "cited_brief_saved": saved,
        "reopened_both_findings": brief is not None and all(text in brief["text"] for text in CORPUS.values()),
    })


def _correction(root, sources):
    run = Rehearsal(root / "correct_while_lookup_pending", sources)
    stale = run.lookup("uncontrolled")
    run.task.revise(REVISED_SCOPE)
    run.mark("user_correction_transcript", text=REVISED_SCOPE)
    current = run.lookup("controlled")
    run.reopen()
    rejected = not run.deliver(stale, "uncontrolled")
    accepted = run.deliver(current, "controlled")
    saved = run.brief([current])
    brief = run.task.current["brief"]
    return run.finish({
        "late_lookup_rejected_after_reopen": rejected, "revised_lookup_accepted": accepted,
        "revised_brief_saved": saved, "latest_scope_persisted": run.task.current["scope"] == REVISED_SCOPE,
        "stale_finding_not_in_brief": brief is not None and brief["text"] == CORPUS["controlled"],
    })


def _cancellation(root, sources):
    run = Rehearsal(root / "cancel_while_lookup_pending", sources)
    pending = run.lookup("controlled")
    cancelled = run.task.cancel()
    run.mark("user_cancel_transcript", accepted=cancelled)
    run.reopen()
    rejected = not run.deliver(pending, "controlled")
    brief_rejected = not run.task.publish_brief(pending.revision, "Stale draft", [pending.work_id])
    return run.finish({
        "cancellation_persisted": cancelled and run.task.current["status"] == "cancelled",
        "late_lookup_rejected": rejected, "late_draft_rejected": brief_rejected,
        "no_brief": run.task.current["brief"] is None and not (run.directory / "brief.json").exists(),
    })


def _timeout(root, sources):
    run = Rehearsal(root / "tool_timeout", sources)
    pending = run.lookup("controlled")
    failed = run.task.fail_work(pending, "lookup timed out")
    run.mark("injected_lookup_timeout", notice="The lookup timed out. No brief was saved.")
    run.reopen()
    rejected = not run.deliver(pending, "controlled")
    return run.finish({
        "timeout_persisted": failed and run.task.current["work"][pending.work_id]["status"] == "failed",
        "late_result_rejected": rejected,
        "no_brief": run.task.current["brief"] is None and not (run.directory / "brief.json").exists(),
    })


def _bad_quote(root, sources):
    run = Rehearsal(root / "reject_bad_citation", sources)
    ticket = run.lookup("controlled")
    run.deliver(ticket, "controlled")
    refused = not run.brief([ticket], wrong_quote=True)
    return run.finish({
        "bad_quote_rejected": refused and run.events[-1]["structural_failures"] == {"quote_mismatch": 1},
        "no_brief": run.task.current["brief"] is None and not (run.directory / "brief.json").exists(),
    })


def simulate(directory):
    root = Path(directory)
    root.mkdir(parents=True, exist_ok=False)
    snapshots = root / "snapshots"
    snapshots.mkdir()
    sources = {}
    for key, document in CORPUS.items():
        sources[key] = snapshots / f"{key}.txt"
        sources[key].write_bytes(document.encode())
    scenarios = [test(root, sources) for test in (_baseline, _correction, _cancellation, _timeout, _bad_quote)]
    artifacts = []
    for path in sorted(item for item in root.rglob("*") if item.is_file()):
        data = path.read_bytes()
        artifacts.append({"path": path.relative_to(root).as_posix(), "bytes": len(data), "sha256": sha256(data).hexdigest()})
    report = {
        "schema": SCHEMA, "origin": "scripted_simulation", "model_requests": 0,
        "simulated_input": "scripted transcripts, deterministic event order, fictional local snapshots",
        "scenarios": scenarios, "artifacts": artifacts,
    }
    _write(root / "report.json", report)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="new evidence directory")
    args = parser.parse_args(argv)
    try:
        report = simulate(args.out)
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")
    for scenario in report["scenarios"]:
        print(f"{scenario['scenario']}: {'PASS' if scenario['passed'] else 'FAIL'}")
    print("Scripted simulation only; no model, ASR, tools over the network, or audio playback.")
    return 0 if all(scenario["passed"] for scenario in report["scenarios"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())

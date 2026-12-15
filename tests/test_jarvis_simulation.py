from hashlib import sha256
import json

import pytest

from benchmarks.jarvis_simulation import main, simulate


def test_scripted_research_rehearsal_creates_only_current_cited_briefs(tmp_path, capsys):
    out = tmp_path / "study"
    assert main(["--out", str(out)]) == 0
    report = json.loads((out / "report.json").read_bytes())
    assert report["origin"] == "scripted_simulation" and report["model_requests"] == 0
    assert len(report["scenarios"]) == 5 and all(item["passed"] for item in report["scenarios"])
    for entry in report["artifacts"]:
        data = (out / entry["path"]).read_bytes()
        assert entry["bytes"] == len(data) and entry["sha256"] == sha256(data).hexdigest()

    root = out / "correct_while_lookup_pending"
    brief = json.loads((root / "brief.json").read_bytes())
    assert {link["source_id"] for link in brief["source_links"]} == {"controlled"}
    assert brief["citation_audit"]["anchor_coverage"] == {"count": 1, "total": 1}
    assert brief["citation_audit"]["unreviewed_claims"] == 1
    trace = json.loads((root / "trace.json").read_bytes())
    rejected = [e for e in trace["events"] if e["kind"] == "lookup_returned" and not e["accepted"]]
    assert [e["source_id"] for e in rejected] == ["uncontrolled"]
    for directory in ("cancel_while_lookup_pending", "tool_timeout", "reject_bad_citation"):
        assert not (out / directory / "brief.json").exists()
    assert "no model, ASR" in capsys.readouterr().out


def test_rehearsal_never_overwrites_prior_output(tmp_path):
    out = tmp_path / "study"
    out.mkdir()
    saved = out / "report.json"
    saved.write_bytes(b"previous result")
    with pytest.raises(FileExistsError):
        simulate(out)
    assert saved.read_bytes() == b"previous result"

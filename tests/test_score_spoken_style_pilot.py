"""Tests for the deterministic spoken-style pilot scorer. No runtime or HTTP."""

import importlib.util
import json
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "score_spoken_style_pilot.py"
spec = importlib.util.spec_from_file_location("score_spoken_style_pilot", SCRIPT)
scorer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(scorer)

CATEGORIES = ("quick", "follow_up", "detail", "brevity_trap")
ARMS = ("stock", "spoken")


def make_inputs(changes=None):
    """Build a valid 40-case run, key and grades; changes override case/arm fields."""
    changes = changes or {}
    run = {"status": "complete", "mode": "full", "rows": []}
    key = {}
    grades = {}
    blind_number = 0
    for category in CATEGORIES:
        for index in range(10):
            case_id = f"{category}-{index:02d}"
            for arm in ARMS:
                blind_number += 1
                blind_id = f"blind-{blind_number:03d}"
                override = dict(changes.get((case_id, arm), {}))
                error = override.get("error")
                tokens = override.get(
                    "reply_tokens", None if error is not None else (100 if arm == "stock" else 70)
                )
                adequate = override.get("adequate", error is None)
                readability = override.get("readability", 0 if error is not None else 2)
                run["rows"].append({
                    "case_id": case_id,
                    "category": category,
                    "arm": arm,
                    "reply_tokens": tokens,
                    "error": error,
                    "audio_s": override.get("audio_s", None if error is not None else 1.0),
                    "truncated": override.get("truncated", False),
                })
                key[blind_id] = {"case_id": case_id, "arm": arm}
                grades[blind_id] = {"adequate": adequate, "readability": readability}
    return run, key, grades


def blind_for(key, case_id, arm):
    for blind_id, entry in key.items():
        if entry["case_id"] == case_id and entry["arm"] == arm:
            return blind_id
    raise AssertionError(f"no blind ID for {case_id} / {arm}")


def score(inputs):
    return scorer.score_pilot(*inputs)


def test_complete_run_with_strong_reduction_advances():
    report = score(make_inputs())
    assert report["status"] == "complete"
    assert report["seed"] == 42
    assert report["resamples"] == 10000
    assert report["advance"] is True
    assert report["decision"] == "advance"
    assert report["overall"]["cases"] == 40
    assert report["quick_follow_up"]["cases"] == 20
    assert report["quick_follow_up"]["stock_reply_tokens"] == 2000
    assert report["quick_follow_up"]["spoken_reply_tokens"] == 1400
    assert report["token_reduction"] == pytest.approx(0.3)
    assert report["token_reduction_ci95"]["low"] == pytest.approx(0.3)
    assert report["token_reduction_ci95"]["high"] == pytest.approx(0.3)
    criteria = report["advancement_criteria"]
    assert criteria["token_reduction_met"] is True
    assert criteria["no_more_generation_failures"] is True
    assert criteria["no_stock_pass_lost_in_detail_or_brevity_trap"] is True
    assert criteria["adequacy_gains_at_least_losses"] is True
    assert criteria["readability_no_drop"] is True
    for category in CATEGORIES:
        assert report["categories"][category]["cases"] == 10


@pytest.mark.parametrize(("spoken_tokens", "expected"), [(80, True), (81, False)])
def test_twenty_percent_token_boundary(spoken_tokens, expected):
    changes = {
        (f"{category}-{index:02d}", "spoken"): {"reply_tokens": spoken_tokens}
        for category in ("quick", "follow_up") for index in range(10)
    }
    report = score(make_inputs(changes))
    assert report["token_reduction"] == pytest.approx(0.2 if expected else 0.19)
    assert report["advancement_criteria"]["token_reduction_met"] is expected
    assert report["advance"] is expected


def test_readability_drop_holds_even_with_token_gain():
    changes = {
        (f"quick-{index:02d}", "spoken"): {"readability": 1}
        for index in range(10)
    }
    report = score(make_inputs(changes))
    assert report["advancement_criteria"]["readability_no_drop"] is False
    assert report["advance"] is False
    assert report["token_reduction"] == pytest.approx(0.3)


def test_more_adequacy_losses_than_gains_holds():
    changes = {
        ("quick-01", "stock"): {"adequate": False},
        ("quick-02", "spoken"): {"adequate": False},
        ("quick-03", "spoken"): {"adequate": False},
    }
    report = score(make_inputs(changes))
    assert report["overall"]["adequacy_gains"] == 1
    assert report["overall"]["adequacy_losses"] == 2
    assert report["advancement_criteria"]["adequacy_gains_at_least_losses"] is False
    assert report["advance"] is False


def test_stock_pass_lost_in_detail_holds_even_when_gains_balance_losses():
    changes = {
        ("detail-01", "spoken"): {"adequate": False},
        ("quick-01", "stock"): {"adequate": False},
    }
    report = score(make_inputs(changes))
    assert report["overall"]["adequacy_gains"] == 1
    assert report["overall"]["adequacy_losses"] == 1
    assert report["advancement_criteria"]["adequacy_gains_at_least_losses"] is True
    assert report["advancement_criteria"]["no_stock_pass_lost_in_detail_or_brevity_trap"] is False
    assert report["advancement_criteria"]["stock_pass_cases_lost_in_detail_or_brevity_trap"] == 1
    assert report["advance"] is False


def test_generation_failure_increase_holds():
    # Stock is inadequate but not an error; spoken errors.  Readability is
    # balanced so only the failure gate flips.
    changes = {
        ("detail-01", "stock"): {"adequate": False, "readability": 0},
        ("detail-01", "spoken"): {"error": "timeout"},
    }
    report = score(make_inputs(changes))
    assert report["advancement_criteria"]["generation_failures"] == {
        "stock": 0, "spoken": 1,
    }
    assert report["advancement_criteria"]["no_more_generation_failures"] is False
    assert report["advancement_criteria"]["readability_no_drop"] is True
    assert report["advance"] is False


@pytest.mark.parametrize("category", ["quick", "follow_up"])
def test_missing_quick_follow_up_tokens_nulls_reduction(category):
    changes = {(f"{category}-01", "spoken"): {"error": "boom"}}
    report = score(make_inputs(changes))
    assert report["token_reduction"] is None
    assert report["token_reduction_ci95"] is None
    assert report["quick_follow_up"]["token_complete"] is False
    assert report["advancement_criteria"]["token_reduction_met"] is False
    assert report["advance"] is False
    # The failed case remains in the other denominators.
    assert report["overall"]["cases"] == 40
    assert report["categories"][category]["cases"] == 10
    assert report["categories"][category]["spoken"]["failures"] == 1


def test_missing_detail_tokens_does_not_null_quick_follow_up_reduction():
    changes = {(f"detail-{index:02d}", "spoken"): {"error": "boom"} for index in range(10)}
    report = score(make_inputs(changes))
    assert report["token_reduction"] == pytest.approx(0.3)
    assert report["quick_follow_up"]["token_complete"] is True
    # Failures and lost detail cases still block advancement.
    assert report["advance"] is False


def test_smoke_and_partial_runs_are_rejected():
    run, key, grades = make_inputs()
    run["mode"] = "smoke"
    with pytest.raises(ValueError, match="mode"):
        scorer.score_pilot(run, key, grades)

    run, key, grades = make_inputs()
    run["status"] = "partial"
    with pytest.raises(ValueError, match="status"):
        scorer.score_pilot(run, key, grades)


def test_missing_or_duplicate_rows_are_rejected():
    run, key, grades = make_inputs()
    run["rows"].pop()
    with pytest.raises(ValueError):
        scorer.score_pilot(run, key, grades)

    run, key, grades = make_inputs()
    run["rows"].append(dict(run["rows"][0]))
    with pytest.raises(ValueError):
        scorer.score_pilot(run, key, grades)


def test_inconsistent_category_is_rejected():
    run, key, grades = make_inputs()
    run["rows"][1]["category"] = "detail"
    with pytest.raises(ValueError, match="inconsistent"):
        scorer.score_pilot(run, key, grades)


def test_bad_row_metrics_are_rejected():
    run, key, grades = make_inputs({("quick-01", "stock"): {"reply_tokens": None}})
    with pytest.raises(ValueError, match="reply_tokens"):
        scorer.score_pilot(run, key, grades)

    run, key, grades = make_inputs({("quick-01", "stock"): {"audio_s": "fast"}})
    with pytest.raises(ValueError, match="audio_s"):
        scorer.score_pilot(run, key, grades)

    run, key, grades = make_inputs({("quick-01", "stock"): {"truncated": 1}})
    with pytest.raises(ValueError, match="truncated"):
        scorer.score_pilot(run, key, grades)


def test_missing_and_extra_grades_are_rejected():
    run, key, grades = make_inputs()
    grades.pop(next(iter(grades)))
    with pytest.raises(ValueError, match="missing"):
        scorer.score_pilot(run, key, grades)

    run, key, grades = make_inputs()
    grades["ghost"] = {"adequate": True, "readability": 2}
    with pytest.raises(ValueError, match="unknown"):
        scorer.score_pilot(run, key, grades)


def test_bad_grade_types_are_rejected():
    run, key, grades = make_inputs()
    blind = next(iter(grades))
    grades[blind] = {"adequate": 1, "readability": 2}
    with pytest.raises(ValueError, match="adequate"):
        scorer.score_pilot(run, key, grades)

    run, key, grades = make_inputs()
    blind = next(iter(grades))
    grades[blind] = {"adequate": True, "readability": 3}
    with pytest.raises(ValueError, match="readability"):
        scorer.score_pilot(run, key, grades)

    run, key, grades = make_inputs()
    blind = next(iter(grades))
    grades[blind] = {"adequate": True, "readability": True}
    with pytest.raises(ValueError, match="readability"):
        scorer.score_pilot(run, key, grades)


def test_failed_row_must_be_graded_false_and_zero():
    run, key, grades = make_inputs({("quick-01", "spoken"): {"error": "boom"}})
    grades[blind_for(key, "quick-01", "spoken")] = {"adequate": True, "readability": 2}
    with pytest.raises(ValueError, match="failed row"):
        scorer.score_pilot(run, key, grades)


def test_key_must_cover_each_run_pair_exactly_once():
    run, key, grades = make_inputs()
    key.pop(next(iter(key)))
    with pytest.raises(ValueError, match="missing"):
        scorer.score_pilot(run, key, grades)

    run, key, grades = make_inputs()
    key["ghost"] = {"case_id": "quick-01", "arm": "stock"}
    with pytest.raises(ValueError, match="more than one"):
        scorer.score_pilot(run, key, grades)


def test_bootstrap_is_deterministic_with_seed_42():
    changes = {}
    for index in range(10):
        changes[(f"quick-{index:02d}", "stock")] = {"reply_tokens": 90 + 3 * index}
        changes[(f"quick-{index:02d}", "spoken")] = {"reply_tokens": 60 + 2 * index}
    first = score(make_inputs(changes))
    second = score(make_inputs(changes))
    assert first["token_reduction_ci95"] == second["token_reduction_ci95"]
    assert first["token_reduction_ci95"]["low"] < first["token_reduction_ci95"]["high"]


def test_cli_writes_exclusive_report(tmp_path):
    run, key, grades = make_inputs()
    run_path, key_path, grades_path = (
        tmp_path / "run.json", tmp_path / "key.json", tmp_path / "grades.json"
    )
    run_path.write_text(json.dumps(run), encoding="utf-8")
    key_path.write_text(json.dumps(key), encoding="utf-8")
    grades_path.write_text(json.dumps(grades), encoding="utf-8")
    out = tmp_path / "score.json"
    args = ["--run", str(run_path), "--key", str(key_path),
            "--grades", str(grades_path), "--out", str(out)]

    assert scorer.main(args) == 0
    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["advance"] is True
    original = out.read_text(encoding="utf-8")

    assert scorer.main(args) == 1
    assert out.read_text(encoding="utf-8") == original


def test_cli_rejects_smoke_run_without_writing_output(tmp_path):
    run, key, grades = make_inputs()
    run["mode"] = "smoke"
    run_path = tmp_path / "run.json"
    key_path = tmp_path / "key.json"
    grades_path = tmp_path / "grades.json"
    run_path.write_text(json.dumps(run), encoding="utf-8")
    key_path.write_text(json.dumps(key), encoding="utf-8")
    grades_path.write_text(json.dumps(grades), encoding="utf-8")
    out = tmp_path / "score.json"

    assert scorer.main(["--run", str(run_path), "--key", str(key_path),
                        "--grades", str(grades_path), "--out", str(out)]) == 1
    assert not out.exists()

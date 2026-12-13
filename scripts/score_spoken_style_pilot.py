"""Compute the predeclared spoken-style pilot decision from one completed run.

Inputs:
  --run     run.json from the paired realtime runner
  --key     blind-ID -> {case_id, arm}
  --grades  blind-ID -> {adequate: bool, readability: 0..2}
  --out     exclusive output JSON path

The decision follows benchmarks/SPOKEN_STYLE_PILOT.md: at least 20% fewer
reply tokens on quick plus follow-up cases, no increase in generation
failures, no stock-pass loss in detail/brevity-trap cases, at least as many
adequacy gains as losses, and no drop in mean spoken readability.  The token
reduction interval is a percentile bootstrap over 10,000 paired resamples,
stratified within category, with seed 42.

This module makes no model, server, or audio measurement.  It reports no
audio-quality or playback-speed claims.
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import sys

import numpy as np

CATEGORIES = ("quick", "follow_up", "detail", "brevity_trap")
ARMS = ("stock", "spoken")
QUICK_FOLLOW_UP = ("quick", "follow_up")
MIN_TOKEN_REDUCTION = 0.20
RESAMPLES = 10_000
SEED = 42
SCHEMA = "turnwave.spoken_style_pilot_score.v1"


def _read_json(path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"Cannot read {path}: {exc}") from exc


def _row_failed(row):
    return row["error"] is not None


def _validate_run(run):
    if not isinstance(run, dict):
        raise ValueError("run must be a JSON object")
    if run.get("status") != "complete":
        raise ValueError("run status must be 'complete'; partial runs cannot be scored")
    if run.get("mode") != "full":
        raise ValueError("run mode must be 'full'; smoke runs are not results")
    rows = run.get("rows")
    if not isinstance(rows, list):
        raise ValueError("run rows must be a list")
    if len(rows) != 80:
        raise ValueError(f"run must contain 80 rows (40 matched pairs), got {len(rows)}")

    seen_pairs = set()
    case_categories = {}
    for index, row in enumerate(rows):
        where = f"run row {index}"
        if not isinstance(row, dict):
            raise ValueError(f"{where} must be an object")
        for key in ("case_id", "category", "arm", "reply_tokens", "error",
                    "audio_s", "truncated"):
            if key not in row:
                raise ValueError(f"{where} is missing '{key}'")

        case_id, category, arm = row["case_id"], row["category"], row["arm"]
        if not isinstance(case_id, str) or not case_id:
            raise ValueError(f"{where} has an invalid case_id")
        if category not in CATEGORIES:
            raise ValueError(f"{where} has an invalid category: {category!r}")
        if arm not in ARMS:
            raise ValueError(f"{where} has an invalid arm: {arm!r}")

        error = row["error"]
        if error is not None and not isinstance(error, str):
            raise ValueError(f"{where} error must be null or a string")
        if type(row["truncated"]) is not bool:
            raise ValueError(f"{where} truncated must be a boolean")
        audio = row["audio_s"]
        if audio is not None:
            if (isinstance(audio, bool) or not isinstance(audio, (int, float))
                    or not math.isfinite(audio) or audio < 0):
                raise ValueError(
                    f"{where} audio_s must be null or a non-negative finite number"
                )

        tokens = row["reply_tokens"]
        if tokens is not None and (type(tokens) is not int or tokens < 0):
            raise ValueError(f"{where} reply_tokens must be null or a non-negative integer")
        if error is None and tokens is None:
            raise ValueError(f"{where} has no reply_tokens and no error")

        pair = (case_id, arm)
        if pair in seen_pairs:
            raise ValueError(f"duplicate run row for {case_id} / {arm}")
        seen_pairs.add(pair)
        if case_categories.setdefault(case_id, category) != category:
            raise ValueError(f"case {case_id} has inconsistent categories")

    if len(case_categories) != 40:
        raise ValueError(
            f"run must contain 40 distinct cases, got {len(case_categories)}"
        )
    counts = Counter(case_categories.values())
    for category in CATEGORIES:
        if counts[category] != 10:
            raise ValueError(
                f"run must contain 10 {category} cases, got {counts[category]}"
            )
    return rows, case_categories


def _validate_key(key, rows):
    if not isinstance(key, dict):
        raise ValueError("key must be a JSON object")
    row_pairs = {(row["case_id"], row["arm"]) for row in rows}
    mapping = {}
    used_pairs = set()
    for blind_id, entry in key.items():
        if not isinstance(blind_id, str) or not blind_id:
            raise ValueError("key IDs must be non-empty strings")
        if (not isinstance(entry, dict) or "case_id" not in entry
                or "arm" not in entry):
            raise ValueError(f"key entry {blind_id!r} must contain case_id and arm")
        case_id, arm = entry["case_id"], entry["arm"]
        if not isinstance(case_id, str) or arm not in ARMS:
            raise ValueError(f"key entry {blind_id!r} is invalid")
        pair = (case_id, arm)
        if pair not in row_pairs:
            raise ValueError(f"key entry {blind_id!r} does not match a run row")
        if pair in used_pairs:
            raise ValueError(
                f"key maps more than one blind ID to {case_id} / {arm}"
            )
        used_pairs.add(pair)
        mapping[blind_id] = pair

    if used_pairs != row_pairs:
        raise ValueError(f"key is missing {len(row_pairs - used_pairs)} run rows")
    return mapping


def _validate_grades(grades, key, rows_by_pair):
    if not isinstance(grades, dict):
        raise ValueError("grades must be a JSON object")
    missing = set(key) - set(grades)
    extra = set(grades) - set(key)
    if missing:
        raise ValueError(f"grades are missing {len(missing)} blind IDs")
    if extra:
        raise ValueError(f"grades contain {len(extra)} unknown blind IDs")

    for blind_id in key:
        grade = grades[blind_id]
        if (not isinstance(grade, dict) or "adequate" not in grade
                or "readability" not in grade):
            raise ValueError(
                f"grade {blind_id!r} must contain adequate and readability"
            )
        adequate, readability = grade["adequate"], grade["readability"]
        if type(adequate) is not bool:
            raise ValueError(f"grade {blind_id!r} adequate must be a boolean")
        if type(readability) is not int or not 0 <= readability <= 2:
            raise ValueError(f"grade {blind_id!r} readability must be 0, 1 or 2")
        row = rows_by_pair[key[blind_id]]
        if _row_failed(row) and (adequate is not False or readability != 0):
            raise ValueError(
                f"failed row {blind_id!r} must be graded adequate=false, readability=0"
            )
    return grades


def _arm_summary(items, arm):
    entries = [item[arm] for item in items]
    complete = all(
        not entry["failed"] and entry["row"]["reply_tokens"] is not None
        for entry in entries
    )
    return {
        "adequate": sum(1 for entry in entries if entry["adequate"]),
        "readability_mean": round(
            sum(entry["readability"] for entry in entries) / len(entries), 6
        ),
        "failures": sum(1 for entry in entries if entry["failed"]),
        "truncated": sum(1 for entry in entries if entry["row"]["truncated"]),
        "reply_tokens": (
            sum(entry["row"]["reply_tokens"] for entry in entries) if complete else None
        ),
        "token_complete": complete,
    }


def _gains_losses(items):
    gains = sum(
        1 for item in items
        if item["spoken"]["adequate"] and not item["stock"]["adequate"]
    )
    losses = sum(
        1 for item in items
        if item["stock"]["adequate"] and not item["spoken"]["adequate"]
    )
    return gains, losses


def _bootstrap_reduction(cases):
    rng = np.random.default_rng(SEED)
    stock_draws = np.zeros(RESAMPLES, dtype=float)
    spoken_draws = np.zeros(RESAMPLES, dtype=float)
    for category in QUICK_FOLLOW_UP:
        items = [case for case in cases if case["category"] == category]
        stock = np.array(
            [case["stock"]["row"]["reply_tokens"] for case in items], dtype=float
        )
        spoken = np.array(
            [case["spoken"]["row"]["reply_tokens"] for case in items], dtype=float
        )
        indices = rng.integers(0, len(stock), size=(RESAMPLES, len(stock)))
        stock_draws += stock[indices].sum(axis=1)
        spoken_draws += spoken[indices].sum(axis=1)

    with np.errstate(divide="ignore", invalid="ignore"):
        reductions = 1.0 - spoken_draws / stock_draws
    reductions = reductions[np.isfinite(reductions)]
    if reductions.size == 0:
        return None
    low, high = np.quantile(reductions, [0.025, 0.975])
    return {"low": round(float(low), 6), "high": round(float(high), 6)}


def score_pilot(run, key, grades):
    """Validate the run/key/grades and return the decision report."""
    rows, case_categories = _validate_run(run)
    rows_by_pair = {(row["case_id"], row["arm"]): row for row in rows}
    blind_pairs = _validate_key(key, rows)
    _validate_grades(grades, blind_pairs, rows_by_pair)
    blind_for_pair = {pair: blind_id for blind_id, pair in blind_pairs.items()}

    cases = []
    for case_id in sorted(case_categories):
        item = {"case_id": case_id, "category": case_categories[case_id]}
        for arm in ARMS:
            row = rows_by_pair[(case_id, arm)]
            grade = grades[blind_for_pair[(case_id, arm)]]
            item[arm] = {
                "row": row,
                "adequate": grade["adequate"],
                "readability": grade["readability"],
                "failed": _row_failed(row),
            }
        cases.append(item)

    categories = {}
    for category in CATEGORIES:
        items = [item for item in cases if item["category"] == category]
        gains, losses = _gains_losses(items)
        categories[category] = {
            "cases": len(items),
            "stock": _arm_summary(items, "stock"),
            "spoken": _arm_summary(items, "spoken"),
            "adequacy_gains": gains,
            "adequacy_losses": losses,
        }

    gains, losses = _gains_losses(cases)
    overall = {
        "cases": len(cases),
        "stock": _arm_summary(cases, "stock"),
        "spoken": _arm_summary(cases, "spoken"),
        "adequacy_gains": gains,
        "adequacy_losses": losses,
    }

    quick_follow_up = [item for item in cases if item["category"] in QUICK_FOLLOW_UP]
    complete_tokens = all(
        not item[arm]["failed"] and item[arm]["row"]["reply_tokens"] is not None
        for item in quick_follow_up for arm in ARMS
    )
    stock_tokens = (
        sum(item["stock"]["row"]["reply_tokens"] for item in quick_follow_up)
        if complete_tokens else None
    )
    spoken_tokens = (
        sum(item["spoken"]["row"]["reply_tokens"] for item in quick_follow_up)
        if complete_tokens else None
    )
    token_reduction = None
    token_ci = None
    if complete_tokens and stock_tokens is not None and stock_tokens > 0:
        token_reduction = round(1.0 - spoken_tokens / stock_tokens, 6)
        token_ci = _bootstrap_reduction(quick_follow_up)

    # Use integer arithmetic for the 20% threshold so 1 - 1600/2000 does not
    # fail because of floating-point representation.
    token_gate = bool(
        complete_tokens and stock_tokens is not None and spoken_tokens is not None
        and stock_tokens > 0 and spoken_tokens * 5 <= stock_tokens * 4
    )
    stock_failures = overall["stock"]["failures"]
    spoken_failures = overall["spoken"]["failures"]
    lost_detail = sum(
        1 for item in cases
        if item["category"] in ("detail", "brevity_trap")
        and item["stock"]["adequate"] and not item["spoken"]["adequate"]
    )
    stock_read = sum(item["stock"]["readability"] for item in cases)
    spoken_read = sum(item["spoken"]["readability"] for item in cases)

    criteria = {
        "minimum_quick_follow_up_token_reduction": MIN_TOKEN_REDUCTION,
        "token_reduction": token_reduction,
        "token_reduction_met": token_gate,
        "generation_failures": {
            "stock": stock_failures,
            "spoken": spoken_failures,
        },
        "no_more_generation_failures": spoken_failures <= stock_failures,
        "stock_pass_cases_lost_in_detail_or_brevity_trap": lost_detail,
        "no_stock_pass_lost_in_detail_or_brevity_trap": lost_detail == 0,
        "adequacy_gains": gains,
        "adequacy_losses": losses,
        "adequacy_gains_at_least_losses": gains >= losses,
        "readability_mean": {
            "stock": overall["stock"]["readability_mean"],
            "spoken": overall["spoken"]["readability_mean"],
        },
        "readability_no_drop": spoken_read >= stock_read,
    }
    advance = all((
        criteria["token_reduction_met"],
        criteria["no_more_generation_failures"],
        criteria["no_stock_pass_lost_in_detail_or_brevity_trap"],
        criteria["adequacy_gains_at_least_losses"],
        criteria["readability_no_drop"],
    ))

    return {
        "schema": SCHEMA,
        "status": "complete",
        "seed": SEED,
        "resamples": RESAMPLES,
        "run": {
            "status": run["status"],
            "mode": run["mode"],
            "cases": len(cases),
            "rows": len(rows),
        },
        "categories": categories,
        "overall": overall,
        "quick_follow_up": {
            "cases": len(quick_follow_up),
            "stock_reply_tokens": stock_tokens,
            "spoken_reply_tokens": spoken_tokens,
            "token_complete": bool(
                complete_tokens and stock_tokens is not None and stock_tokens > 0
            ),
            "token_reduction": token_reduction,
            "token_reduction_ci95": token_ci,
        },
        "token_reduction": token_reduction,
        "token_reduction_ci95": token_ci,
        "advancement_criteria": criteria,
        "advance": advance,
        "decision": "advance" if advance else "hold",
    }


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", required=True, type=Path, help="completed run.json")
    parser.add_argument("--key", required=True, type=Path, help="blind ID to arm key")
    parser.add_argument("--grades", required=True, type=Path, help="blind ID to grades")
    parser.add_argument("--out", required=True, type=Path, help="output JSON; must not exist")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        report = score_pilot(
            _read_json(args.run), _read_json(args.key), _read_json(args.grades)
        )
        with args.out.open("x", encoding="utf-8") as handle:
            json.dump(report, handle, indent=2, ensure_ascii=False)
            handle.write("\n")
    except (OSError, ValueError, TypeError) as exc:
        print(f"Score error: {exc}", file=sys.stderr)
        return 1
    print(json.dumps({
        "advance": report["advance"],
        "decision": report["decision"],
        "token_reduction": report["token_reduction"],
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

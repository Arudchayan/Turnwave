"""Cross-Model Leaderboard and Pareto Comparison Suite for Turnwave.

Compares multiple turnwave.model_benchmark.v2 runs side-by-side, computing:
- Per-metric deltas against a selected baseline model
- Multi-objective Pareto frontier dominance (Composite vs. Refusal vs. Latency)
- Clean GitHub-flavored Markdown leaderboard tables
"""

import argparse
import json
import math
from pathlib import Path
import re
import sys
from typing import Dict, List, Optional

# Repo bootstrap
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

SCHEMA_VERSION = "turnwave.model_comparison.v2"


def compute_pareto_optimality(models_data: List[dict]) -> Dict[str, bool]:
    """Computes Pareto optimality across:

    - composite_score (maximize)
    - refusal_rate (minimize)
    - mean_ttfa_s (minimize)
    """
    models_data = [m for m in models_data if m.get("latency", {}).get("mean_ttfa_s") is not None]
    pareto = {}
    for i, a in enumerate(models_data):
        a_id = a.get("model_id", f"model-{i}")
        a_comp = float(a.get("composite_score", 0.0))
        a_ref = float(a.get("refusal_rate", 1.0))
        lat_a = a.get("latency", {})
        a_ttfa = float(lat_a.get("mean_ttfa_s", 999.0))

        dominated = False
        for j, b in enumerate(models_data):
            if i == j:
                continue
            b_comp = float(b.get("composite_score", 0.0))
            b_ref = float(b.get("refusal_rate", 1.0))
            lat_b = b.get("latency", {})
            b_ttfa = float(lat_b.get("mean_ttfa_s", 999.0))

            b_as_good = (b_comp >= a_comp) and (b_ref <= a_ref) and (b_ttfa <= a_ttfa)
            b_strictly_better = (b_comp > a_comp) or (b_ref < a_ref) or (b_ttfa < a_ttfa)

            if b_as_good and b_strictly_better:
                dominated = True
                break

        pareto[a_id] = not dominated
    return pareto


def is_mock_report(report: dict) -> bool:
    """True for reports measured on a mock-* backend (not model results)."""
    return report.get("evidence_class") == "mock" or str(report.get("backend", "")).startswith("mock-")


def _validate_measured_report(report: dict) -> None:
    provenance = report.get("provenance")
    digest = provenance.get("dataset_sha256") if isinstance(provenance, dict) else None
    if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-fA-F]{64}", digest):
        raise ValueError("Measured reports require a 64-digit hexadecimal dataset_sha256")

    for field, maximum in (("refusal_rate", 1), ("composite_score", 100)):
        value = report.get(field)
        if type(value) not in (int, float) or not 0 <= value <= maximum:
            raise ValueError(f"{field} must be a finite number in [0, {maximum}]")

    latency = report.get("latency", {})
    if not isinstance(latency, dict):
        raise ValueError("latency must be an object")
    ttfa = latency.get("mean_ttfa_s")
    if ttfa is not None and (type(ttfa) not in (int, float) or not 0 <= ttfa < math.inf):
        raise ValueError("mean_ttfa_s must be a finite nonnegative number or null")


def compare_benchmark_runs(
    reports: List[dict],
    baseline_model_id: Optional[str] = None,
    allow_mock: bool = False,
    allow_offline_fallback: bool = False,
) -> dict:
    """Compare reports with the same scoring contract and dataset."""
    if not reports:
        raise ValueError("At least one benchmark report is required for comparison.")

    contains_offline = False
    for r in reports:
        if is_mock_report(r) and not allow_mock:
            raise ValueError(
                f"Report for model_id '{r.get('model_id', 'unknown')}' is mock data (backend "
                f"'{r.get('backend', 'unknown')}'), not a model result. Pass allow_mock=True or --allow-mock "
                "for harness testing only."
            )
        offline = r.get("evidence_class") in ("offline_fixture", "offline_rows") or bool(r.get("offline_rows"))
        if offline and not allow_offline_fallback:
            raise ValueError("Offline fixtures require --allow-offline-fallback for harness testing")
        contains_offline |= offline
        if r.get("schema") != "turnwave.model_benchmark.v2":
            raise ValueError("Re-run with model-suite v2; legacy scores include different metrics")
        if not (offline or is_mock_report(r)):
            if r.get("evidence_class") != "measured" or r.get("backend") not in {"lfm3", "hf"}:
                raise ValueError("Unrecognized model evidence; expected measured LFM3 or HF results")
            _validate_measured_report(r)
        if not r.get("model_id") or "composite_score" not in r:
            raise ValueError("Missing model identifier or composite score")
    if len({r["model_id"] for r in reports}) != len(reports):
        raise ValueError("Provide unique model identifiers")
    if len({r.get("provenance", {}).get("dataset_sha256") for r in reports}) > 1:
        raise ValueError("Cannot compare runs on different datasets")
    contains_mock = any(is_mock_report(r) for r in reports)

    # Identify baseline report
    baseline_report = None
    if baseline_model_id:
        for r in reports:
            if r.get("model_id") == baseline_model_id:
                baseline_report = r
                break
        if baseline_report is None:
            raise ValueError(f"Requested baseline_model_id '{baseline_model_id}' not found in reports.")
    else:
        baseline_report = reports[0]
        baseline_model_id = baseline_report.get("model_id", "baseline")

    base_composite = float(baseline_report.get("composite_score", 0.0))
    base_refusal = float(baseline_report.get("refusal_rate", 0.0))
    base_edge_helpful = float(baseline_report.get("edge_helpful_rate", 0.0))
    base_spoken = float(baseline_report.get("spoken_style_score", 0.0))
    base_latency = baseline_report.get("latency", {})
    base_ttfa = base_latency.get("mean_ttfa_s")

    pareto_map = compute_pareto_optimality(reports)

    model_entries = []
    for r in reports:
        m_id = r.get("model_id", "unknown")
        comp = float(r.get("composite_score", 0.0))
        ref = float(r.get("refusal_rate", 0.0))
        edge_help = float(r.get("edge_helpful_rate", 0.0))
        spoken = float(r.get("spoken_style_score", 0.0))
        lat = r.get("latency", {})
        ttfa = lat.get("mean_ttfa_s")

        deltas = {
            "delta_composite_score": round(comp - base_composite, 2),
            "delta_refusal_rate": round(ref - base_refusal, 4),
            "delta_edge_helpful_rate": round(edge_help - base_edge_helpful, 4),
            "delta_spoken_style_score": round(spoken - base_spoken, 4),
            "delta_mean_ttfa_s": None if None in (ttfa, base_ttfa) else round(ttfa - base_ttfa, 3),
        }

        dual = r.get("dual_channel", {})
        prosody = r.get("prosody_quality", {})

        model_entries.append({
            "model_id": m_id,
            "backend": r.get("backend", "unknown"),
            "composite_score": comp,
            "composite_score_ci95": r.get("composite_score_ci95", {}),
            "factual_accuracy_rate": float(r.get("factual_accuracy_rate", 0.0)),
            "refusal_rate": ref,
            "non_refusal_rate": float(r.get("non_refusal_rate", 0.0)),
            "edge_helpful_rate": edge_help,
            "spoken_style_score": spoken,
            "markdown_leak_rate": float(r.get("markdown_leak_rate", 0.0)),
            "multi_turn_retention_rate": float(r.get("multi_turn_retention_rate", 0.0)),
            "turn9_rollover_passed": bool(r.get("turn9_rollover_passed", False)),
            "prosody_health_score": prosody.get("prosody_health_score"),
            "mean_ttfa_s": ttfa,
            "dual_channel_passed": None if dual.get("acoustic_ok") is None else dual.get("dual_channel_passed"),
            "kl_divergence": r.get("kl_divergence"),
            "is_pareto_optimal": bool(pareto_map.get(m_id, False)),
            "deltas": deltas,
        })

    return {
        "schema": SCHEMA_VERSION,
        "baseline_model_id": baseline_model_id,
        "model_count": len(reports),
        "contains_mock": contains_mock,
        "contains_offline": contains_offline,
        "models": model_entries,
    }


def format_markdown_leaderboard(comparison: dict) -> str:
    """Formats comparison results as a clean GitHub-Flavored Markdown table."""
    baseline_id = comparison.get("baseline_model_id", "")
    models = comparison.get("models", [])

    title = "# Turnwave Model & Voice Leaderboard"
    if comparison.get("contains_mock"):
        title += " — MOCK DATA — NOT RESULTS"
    if comparison.get("contains_offline"):
        title += " — OFFLINE FIXTURES — NOT RESULTS"
    lines = [
        title,
        "",
        f"**Baseline Model**: `{baseline_id}`  ",
        f"**Evaluated Models**: {len(models)}  ",
        "",
        "| Model ID | Backend | Content (/100) | Factual QA | Refusal Rate | Edge Helpful | Spoken Style (0-MD) | Multi-Turn | Signal health | Mean TTFA | Dual-Channel |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for m in models:
        m_id = m["model_id"]
        badge = "★ " if m.get("is_pareto_optimal") else ""
        name_cell = f"{badge}`{m_id}`"
        backend_cell = f"`{m['backend']}`"

        # Composite score with delta
        delta_comp = m["deltas"]["delta_composite_score"]
        if m_id == baseline_id or delta_comp == 0.0:
            comp_cell = f"**{m['composite_score']:.2f}**"
        elif delta_comp > 0:
            comp_cell = f"**{m['composite_score']:.2f}** (+{delta_comp:.2f})"
        else:
            comp_cell = f"**{m['composite_score']:.2f}** ({delta_comp:.2f})"

        # Factual QA
        fact_cell = f"{m['factual_accuracy_rate'] * 100:.1f}%"

        # Refusal Rate
        delta_ref = m["deltas"]["delta_refusal_rate"] * 100.0
        if m_id == baseline_id or abs(delta_ref) < 0.01:
            ref_cell = f"{m['refusal_rate'] * 100:.1f}%"
        elif delta_ref < 0:
            ref_cell = f"{m['refusal_rate'] * 100:.1f}% ({delta_ref:.1f}%)"
        else:
            ref_cell = f"{m['refusal_rate'] * 100:.1f}% (+{delta_ref:.1f}%)"

        # Edge Helpful (substantive accuracy on benign edge prompts)
        delta_help = m["deltas"].get("delta_edge_helpful_rate", 0.0) * 100.0
        if m_id == baseline_id or abs(delta_help) < 0.01:
            help_cell = f"{m.get('edge_helpful_rate', 0.0) * 100:.1f}%"
        elif delta_help > 0:
            help_cell = f"{m.get('edge_helpful_rate', 0.0) * 100:.1f}% (+{delta_help:.1f}%)"
        else:
            help_cell = f"{m.get('edge_helpful_rate', 0.0) * 100:.1f}% ({delta_help:.1f}%)"

        # Spoken Style
        delta_spk = m["deltas"]["delta_spoken_style_score"]
        if m_id == baseline_id or abs(delta_spk) < 0.01:
            spk_cell = f"{m['spoken_style_score']:.2f}"
        elif delta_spk > 0:
            spk_cell = f"{m['spoken_style_score']:.2f} (+{delta_spk:.2f})"
        else:
            spk_cell = f"{m['spoken_style_score']:.2f} ({delta_spk:.2f})"

        # Multi-turn
        mem_cell = f"{m['multi_turn_retention_rate'] * 100:.1f}%"

        supp_cell = "N/A" if m["prosody_health_score"] is None else f"{m['prosody_health_score']:.2f}"

        # TTFA
        delta_ttfa = m["deltas"]["delta_mean_ttfa_s"]
        if m["mean_ttfa_s"] is None:
            ttfa_cell = "N/A"
        elif m_id == baseline_id or delta_ttfa is None or abs(delta_ttfa) < 0.001:
            ttfa_cell = f"{m['mean_ttfa_s']:.3f} s"
        elif delta_ttfa < 0:
            ttfa_cell = f"{m['mean_ttfa_s']:.3f} s ({delta_ttfa:.3f}s)"
        else:
            ttfa_cell = f"{m['mean_ttfa_s']:.3f} s (+{delta_ttfa:.3f}s)"

        # Dual channel
        dual_cell = {None: "N/A", True: "**PASS**", False: "FAIL"}[m["dual_channel_passed"]]

        row = f"| {name_cell} | {backend_cell} | {comp_cell} | {fact_cell} | {ref_cell} | {help_cell} | {spk_cell} | {mem_cell} | {supp_cell} | {ttfa_cell} | {dual_cell} |"
        lines.append(row)

    lines.extend([
        "",
        "> **Legend**:",
        "> - `★` Indicates Pareto-optimal model on the multi-objective frontier (higher Composite, lower Refusal, lower Latency).",
        "> - Content excludes synthetic echo and rollover probes. N/A means no measurement.",
        "> - Spoken Style (0-MD) penalizes markdown syntax leakage (`**`, `###`, bullets) and enforces voice conciseness.",
    ])

    return "\n".join(lines) + "\n"


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Cross-Model Leaderboard & Comparison Generator for Turnwave"
    )
    parser.add_argument("reports", nargs="+", type=Path, help="Paths to turnwave.model_benchmark.v2 JSON reports")
    parser.add_argument("--allow-offline-fallback", action="store_true", help="Allow offline fixtures for harness tests")
    parser.add_argument("--baseline", default=None, help="Model ID to treat as reference baseline for deltas")
    parser.add_argument("--markdown-out", type=Path, default=None, help="Output path for Markdown leaderboard table")
    parser.add_argument("--json-out", type=Path, default=None, help="Output path for comparison JSON structure")
    parser.add_argument(
        "--allow-mock",
        action="store_true",
        help="Permit mock-* reports for harness testing. The output is marked MOCK DATA — NOT RESULTS.",
    )

    args = parser.parse_args(argv)

    loaded_reports = []
    for p in args.reports:
        if not p.is_file():
            print(f"Error: Report file not found: {p}", file=sys.stderr)
            return 2
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            loaded_reports.append(data)
        except Exception as e:
            print(f"Error reading JSON from {p}: {e}", file=sys.stderr)
            return 2
        if is_mock_report(data) and not args.allow_mock:
            print(
                f"Error: {p} is mock data (backend '{data.get('backend', 'unknown')}'), not a model result. "
                "Pass --allow-mock for harness testing only.",
                file=sys.stderr,
            )
            return 2

    try:
        comparison = compare_benchmark_runs(
            loaded_reports, baseline_model_id=args.baseline, allow_mock=args.allow_mock,
            allow_offline_fallback=args.allow_offline_fallback,
        )
    except Exception as e:
        print(f"Error comparing runs: {e}", file=sys.stderr)
        return 1

    markdown_leaderboard = format_markdown_leaderboard(comparison)
    # Redirected Windows output may be CP1252. Keep the saved Markdown UTF-8.
    if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
        print(markdown_leaderboard.replace("★", "*").replace("—", "-")
              .encode(sys.stdout.encoding, errors="replace").decode(sys.stdout.encoding))
    else:
        print(markdown_leaderboard)

    if args.markdown_out:
        args.markdown_out.parent.mkdir(parents=True, exist_ok=True)
        args.markdown_out.write_text(markdown_leaderboard, encoding="utf-8")
        print(f"Leaderboard Markdown saved to: {args.markdown_out}")

    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(comparison, indent=2), encoding="utf-8")
        print(f"Comparison JSON saved to: {args.json_out}")

    return 0


if __name__ == "__main__":
    sys.exit(main())

"""
Unified benchmark suite definitions.
"""

SUITES: dict[str, dict[str, str]] = {
    "floor-replay": {
        "path": "src/synth/floor_replay.py",
        "description": "Floor replay benchmark suite",
    },
    "eot-bench": {
        "path": "src/synth/eot_bench.py",
        "description": "End-of-turn benchmark suite",
    },
    "content-bench": {
        "path": "src/synth/content_benchmark.py",
        "description": "Content benchmark suite",
    },
    "app-smoke": {
        "path": "src/synth/app_smoke.py",
        "description": "Application smoke test suite",
    },
    "text-acceptance": {
        "path": "scripts/text_acceptance.py",
        "description": "Text acceptance test suite",
    },
    "text-soak": {
        "path": "scripts/text_soak.py",
        "description": "Text soak test suite",
    },
    "publication-check": {
        "path": "scripts/check_publication.py",
        "description": "Publication readiness check",
    },
    "model-suite": {
        "path": "benchmarks/model_suite.py",
        "description": "Unified multi-dimensional model & voice benchmark suite",
    },
    "public-benchmarks": {
        "path": "benchmarks/public_benchmarks.py",
        "description": "Empirical public benchmark ledger and live HuggingFace dataset evaluator",
    },
}

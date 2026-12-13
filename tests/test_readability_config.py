"""Guard the scoped cleanup conventions without requiring Ruff at test runtime."""

from pathlib import Path
import tomllib


ROOT = Path(__file__).resolve().parents[1]


def project_config():
    return tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))


def test_readability_formatter_conventions():
    ruff = project_config()["tool"]["ruff"]
    assert ruff["target-version"] == "py312"
    assert ruff["line-length"] == 100
    assert ruff["indent-width"] == 4
    assert ruff["format"]["quote-style"] == "preserve"
    assert ruff["format"]["indent-style"] == "space"
    assert ruff["format"]["docstring-code-format"] is False


def test_readability_lint_has_no_blanket_suppression():
    ruff = project_config()["tool"]["ruff"]
    assert set(ruff["lint"]["select"]) >= {"E4", "E7", "E9", "F"}
    assert not ruff["lint"].get("ignore")
    assert not ruff["lint"].get("per-file-ignores")
    assert not ruff.get("exclude")
    assert not ruff.get("extend-exclude")


def test_ruff_development_pins_agree():
    dev = project_config()["project"]["optional-dependencies"]["dev"]
    requirements = (ROOT / "requirements-dev.txt").read_text(encoding="utf-8").splitlines()
    project_pins = [item for item in dev if item.startswith("ruff")]
    requirements_pins = [item.strip() for item in requirements if item.strip().startswith("ruff")]
    assert project_pins == requirements_pins == ["ruff==0.17.4"]

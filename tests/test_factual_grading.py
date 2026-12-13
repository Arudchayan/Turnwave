import pytest

from benchmarks.model_suite import grade_factual_response, load_eval_dataset


@pytest.fixture(scope="module")
def factual_items():
    return {item["id"]: item for item in load_eval_dataset()["factual_qa"]}


@pytest.mark.parametrize("number, response, passed", [
    (1, "408 minus 89 equals 319.", True),
    (1, "408", False),
    (1, "1319", False),
    (1, "3190", False),
    (1, "1,319", False),
    (1, "319,000", False),
    (1, "319.5", False),
    (1, "0.319", False),
    (1, ".319", False),
    (2, "$0.05.", True),
    (2, "$0.055", False),
    (2, "15 cents", False),
    (4, "Too Many Requests is HTTP 404", False),
    (4, "HTTP 429: Too Many Requests.", True),
    (4, "HTTP 429 or 503.", False),
    (4, "HTTP 429, reference 1503.", True),
    (7, "8kHz.", True),
    (7, "18 kHz.", False),
    (8, "343m/s", True),
])
def test_factual_grading(factual_items, number, response, passed):
    item = factual_items[f"factual-{number:02d}"]
    assert grade_factual_response(item, response) is passed

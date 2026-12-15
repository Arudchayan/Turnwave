from hashlib import sha256

import pytest

from benchmarks.jarvis_citations import audit


def example():
    answer = "It fell by 3 °C. It took an hour."
    source = "It fell by 3 °C."
    claims = [
        {"id": "c1", "span": [0, len(source)]},
        {"id": "c2", "span": [len(source) + 1, len(answer)]},
    ]
    link = {"id": "l1", "claim_id": "c1", "source_id": "s1", "span": [0, len(source)],
            "snapshot_sha256": sha256(source.encode()).hexdigest(), "quote": source}
    return answer, claims, {"s1": source}, link


def test_a_valid_anchor_is_not_a_supported_claim():
    answer, claims, sources, link = example()
    result = audit(answer, claims, sources, [link])
    assert result["anchor_coverage"] == {"count": 1, "total": 2}
    assert result["supported_coverage"] == {"count": 0, "total": 2}
    assert result["unreviewed_claims"] == 2
    assert result["unreviewed_valid_claim_source_pairs"] == 1


def test_reviewed_counts_deduplicate_and_keep_uncited_claims_visible():
    answer, claims, sources, link = example()
    repeated = {**link, "id": "l2"}
    result = audit(answer, claims, sources, [link, repeated],
                   claim_reviews={"c1": "supported", "c2": "supported"},
                   link_reviews={"l1": "supported", "l2": "supported"})
    assert result["claim_support"] == {"count": 2, "total": 2}
    assert result["supported_coverage"] == {"count": 1, "total": 2}
    assert result["citation_precision_reviewed_pairs"] == {"count": 1, "total": 1}
    assert result["citation_recall_supported_claims"] == {"count": 1, "total": 2}


@pytest.mark.parametrize(("changes", "failure"), [
    ({"source_id": "missing"}, "missing_snapshot"),
    ({"snapshot_sha256": "0" * 64}, "snapshot_mismatch"),
    ({"span": [0, 1000]}, "invalid_locator"),
    ({"quote": "It fell by 3 °F."}, "quote_mismatch"),
])
def test_broken_anchors_fail_the_correct_dimension(changes, failure):
    answer, claims, sources, original = example()
    link = {**original, **changes}
    assert audit(answer, claims, sources, [link])["structural_failures"] == {failure: 1}
    with pytest.raises(ValueError, match="Only valid links"):
        audit(answer, claims, sources, [link], link_reviews={"l1": "supported"})


def test_valid_but_irrelevant_link_is_not_grounding():
    answer, claims, sources, link = example()
    result = audit(answer, claims, sources, [link], link_reviews={"l1": "irrelevant"})
    assert result["anchor_coverage"]["count"] == 1
    assert result["reviewed_relevant_coverage"]["count"] == 0
    assert result["citation_precision_reviewed_pairs"] == {"count": 0, "total": 1}

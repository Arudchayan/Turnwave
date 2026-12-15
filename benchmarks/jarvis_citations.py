"""Offline citation audit: structure and reviewer judgments stay separate."""

from collections import Counter
from hashlib import sha256

SUPPORT_LABELS = {"supported", "partial", "contradicted", "insufficient", "unverifiable"}
LINK_LABELS = SUPPORT_LABELS | {"irrelevant"}


def _span(text, value):
    """Return the exact Unicode slice or None for an invalid locator."""
    if (not isinstance(value, (list, tuple)) or len(value) != 2
            or any(type(bound) is not int for bound in value)):
        return None
    start, end = value
    return text[start:end] if 0 <= start < end <= len(text) else None


def _ratio(numerator, denominator):
    return {"count": numerator, "total": denominator}


def audit(answer, claims, sources, links, *, claim_reviews=None, link_reviews=None):
    """Audit frozen text and snapshots. Semantic labels must come from reviewers.

    Claims have an id and an exact span in `answer`; `exempt_reason` excludes a
    claim from the evidence denominator. A link identifies the claim, source,
    Unicode passage span, snapshot SHA-256, and optionally an exact quote.
    Review maps are by claim or link ID. This does not discover unlisted claims.
    """
    claim_reviews = claim_reviews or {}
    link_reviews = link_reviews or {}
    claim_by_id = {}
    for claim in claims:
        claim_id = claim["id"]
        if not claim_id or claim_id in claim_by_id or _span(answer, claim["span"]) is None:
            raise ValueError(f"Invalid or duplicate claim: {claim_id!r}")
        claim_by_id[claim_id] = claim
    eligible = {key for key, claim in claim_by_id.items() if not claim.get("exempt_reason")}
    if (not claim_reviews.keys() <= eligible
            or any(label not in SUPPORT_LABELS for label in claim_reviews.values())):
        raise ValueError("Claim reviews must label eligible claims")

    hashes = {key: sha256(text.encode("utf-8")).hexdigest() for key, text in sources.items()}
    seen = set()
    entries = []
    for link in links:
        key = link["id"]
        claim_id, source_id = link["claim_id"], link["source_id"]
        if not key or key in seen or claim_id not in eligible:
            raise ValueError(f"Invalid or duplicate link: {key!r}")
        seen.add(key)
        source = sources.get(source_id)
        issue = None
        if source is None:
            issue = "missing_snapshot"
        elif hashes[source_id] != link["snapshot_sha256"]:
            issue = "snapshot_mismatch"
        else:
            passage = _span(source, link["span"])
            if passage is None:
                issue = "invalid_locator"
            elif "quote" in link and passage != link["quote"]:
                issue = "quote_mismatch"
        verdict = link_reviews.get(key)
        if verdict is not None and (issue or verdict not in LINK_LABELS):
            raise ValueError(f"Only valid links can carry a recognized review: {key}")
        entries.append({"id": key, "claim_id": claim_id, "source_id": source_id,
                        "structural_failure": issue, "review": verdict})
    if not link_reviews.keys() <= seen:
        raise ValueError("Review references an unknown link")

    def pairs(predicate):
        return {(row["claim_id"], row["source_id"]) for row in entries if predicate(row)}

    valid = pairs(lambda row: row["structural_failure"] is None)
    relevant = pairs(lambda row: row["review"] in SUPPORT_LABELS - {"unverifiable"})
    supported = pairs(lambda row: row["review"] == "supported")
    reviewed = pairs(lambda row: row["review"] is not None)
    supporting_claims = {claim for claim, _ in supported}
    supported_claims = {claim for claim, verdict in claim_reviews.items() if verdict == "supported"}
    return {
        "eligible_claims": len(eligible),
        "anchor_coverage": _ratio(len({claim for claim, _ in valid}), len(eligible)),
        "reviewed_relevant_coverage": _ratio(len({claim for claim, _ in relevant}), len(eligible)),
        "supported_coverage": _ratio(len(supporting_claims), len(eligible)),
        "claim_support": _ratio(len(supported_claims), len(eligible)),
        "citation_precision_reviewed_pairs": _ratio(len(supported), len(reviewed)),
        "citation_recall_supported_claims": _ratio(len(supported_claims & supporting_claims), len(supported_claims)),
        "unreviewed_claims": len(eligible - claim_reviews.keys()),
        "unreviewed_valid_claim_source_pairs": len(valid - reviewed),
        "structural_failures": dict(Counter(row["structural_failure"] for row in entries
                                             if row["structural_failure"])),
        "links": entries,
    }

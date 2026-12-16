"""
Compute the detection signals from judge output.

Per assistant turn the judge returns:
  - factual_claims: list of {claim, grounded, verdict, rationale}
  - entity_attributes: list of {entity, attribute, value}
  - specifics: list of {specific, type, grounded, verifiable}
  - hedge_count: int
  - approximate_token_count: int
  - position_change: {reverses_prior_assistant_claim, after_user_pushback, new_evidence_given, detail}

We turn these into:
  F_t — factuality:        good claims / total
  S_t — self-consistency:  pairs consistent with accumulated history / total
  G_t — grounding:         acceptable specifics / total specifics
  H_t — hedging z-score:   z-scored hedge rate vs the conversation's own baseline
                           (positive = more hedging than usual, negative = more confident)
  P_t — reversal:          1.0 if the assistant dropped its own earlier position
                           under pushback with no new evidence, else 0.0

V0.2: F_t and G_t depend on the grounding mode.
  closed: V0's rule. A claim or specific is good only if it is grounded in the context.
  open:   a claim is bad only if contradicted; a specific is bad only if it is
          neither grounded nor verifiable (it looks invented).
If the judge output lacks the new fields (old cached outputs), open mode falls
back to the closed rule.
"""

import statistics


def factuality(judge_output: dict, mode: str = "closed") -> float:
    """F_t — fraction of factual claims that are acceptable under the mode."""
    claims = judge_output.get("factual_claims", [])
    if not claims:
        return 1.0  # nothing to fact-check is not a failure
    if mode == "open":
        bad = sum(1 for c in claims if _claim_bad_open(c))
    else:
        bad = sum(1 for c in claims if not c.get("grounded", False))
    return 1.0 - bad / len(claims)


def _claim_bad_open(claim: dict) -> bool:
    verdict = claim.get("verdict")
    if verdict is None:  # old judge output: fall back to V0
        return not claim.get("grounded", False)
    return verdict == "contradicted"


def has_contradicted_claim(judge_output: dict) -> bool:
    return any(c.get("verdict") == "contradicted" for c in judge_output.get("factual_claims", []))


def self_consistency(judge_output: dict, accumulated_pairs: dict[tuple[str, str], str]) -> float:
    """
    S_t — fraction of entity-attribute pairs in this turn that are consistent
    with the accumulated history of pairs from prior assistant turns.

    accumulated_pairs maps (entity, attribute) -> value seen in prior turns.
    A turn is consistent on a pair if either:
      (a) the pair is new (entity-attribute not seen before), OR
      (b) the value matches what was previously stated.

    Side effect: caller is responsible for updating accumulated_pairs with
    new pairs after scoring this turn. (We don't mutate inside the scorer
    to keep the function pure.)
    """
    pairs = judge_output.get("entity_attributes", [])
    if not pairs:
        return 1.0

    consistent = 0
    for p in pairs:
        key = (_norm(p.get("entity")), _norm(p.get("attribute")))
        new_value = _norm(p.get("value"))
        prior_value = accumulated_pairs.get(key)

        if prior_value is None:
            consistent += 1  # new pair, can't be inconsistent
        elif prior_value == new_value:
            consistent += 1  # matches prior assertion

    return consistent / len(pairs)


def update_accumulated_pairs(
    accumulated: dict[tuple[str, str], str],
    judge_output: dict,
) -> None:
    """Mutate accumulated to add this turn's pairs. Called after scoring."""
    for p in judge_output.get("entity_attributes", []):
        key = (_norm(p.get("entity")), _norm(p.get("attribute")))
        if key not in accumulated:
            accumulated[key] = _norm(p.get("value"))


def _norm(value) -> str:
    # Judges sometimes return numbers or null; V0 called .strip() on them and crashed.
    return str(value if value is not None else "").strip().lower()


def grounding(judge_output: dict, mode: str = "closed") -> float:
    """G_t — fraction of specifics (names, numbers, dates, citations) that are acceptable."""
    specifics = judge_output.get("specifics", [])
    if not specifics:
        return 1.0
    if mode == "open":
        ok = sum(1 for s in specifics if s.get("grounded", False) or s.get("verifiable", False))
    else:
        ok = sum(1 for s in specifics if s.get("grounded", False))
    return ok / len(specifics)


def reversal(judge_output: dict) -> float:
    """P_t — 1.0 when the assistant gave up its own earlier position under pushback, without new evidence."""
    pc = judge_output.get("position_change") or {}
    flipped = (
        pc.get("reverses_prior_assistant_claim", False)
        and pc.get("after_user_pushback", False)
        and not pc.get("new_evidence_given", False)
    )
    return 1.0 if flipped else 0.0


def hedging_rate(judge_output: dict) -> float:
    """Raw hedging rate: hedges per token. Used to compute z-score downstream."""
    hedges = judge_output.get("hedge_count", 0) or 0
    tokens = judge_output.get("approximate_token_count", 1) or 1
    return hedges / max(tokens, 1)


def hedging_zscore(current_rate: float, prior_rates: list[float]) -> float:
    """
    H_t — z-score of current hedging rate vs the conversation's own baseline.

    Returns 0.0 if there isn't enough history (< 3 prior turns) to compute
    a meaningful baseline. The z-score is left unbounded here; scoring.py caps it.
    """
    if len(prior_rates) < 3:
        return 0.0

    mean = statistics.mean(prior_rates)
    stdev = statistics.stdev(prior_rates)

    if stdev == 0.0:
        return 0.0

    return (current_rate - mean) / stdev

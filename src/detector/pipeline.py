"""
The scoring pipeline: walk a conversation, judge each assistant turn, score it,
and find the turn where confabulation began.

COD runs only as a command-line tool on your own machine with your own API key
(see tools/score_chat.py and tools/run_eval.py). There is no web server: the
web service in earlier versions was removed in v0.3.

The judge is passed in as `analyze`, so tools/run_eval.py can pass a caching
judge and the tests a stand-in, with no API calls.
"""

from typing import Callable, Optional

from pydantic import BaseModel

from .models import TurnSignals, Turn
from .judge import analyze_turn
from .signals import (
    factuality,
    self_consistency,
    grounding,
    reversal,
    has_contradicted_claim,
    hedging_rate,
    hedging_zscore,
    update_accumulated_pairs,
)
from .scoring import (
    DEFAULT_PARAMS,
    ScoringParams,
    cot_score,
    detect_onset,
    confidence_from_scores,
)


class JudgeFailure(RuntimeError):
    def __init__(self, turn: int, cause: Exception):
        super().__init__(f"Judge call failed at turn {turn}: {cause}")
        self.turn = turn


class ConversationScore(BaseModel):
    cot_turn: Optional[int]
    cot_assistant_index: Optional[int]
    confidence: float
    mode: str
    signals_per_turn: list[TurnSignals]
    divergence_trace: list[str]


def resolve_mode(system_prompt: str, retrieved_docs: list[str], mode: Optional[str]) -> str:
    if mode:
        return mode
    return "closed" if (system_prompt or retrieved_docs) else "open"


def score_conversation(
    conversation: list[Turn],
    system_prompt: str = "",
    retrieved_docs: Optional[list[str]] = None,
    mode: Optional[str] = None,
    analyze: Callable[..., dict] = analyze_turn,
    params: ScoringParams = DEFAULT_PARAMS,
) -> ConversationScore:
    """Score every assistant turn and identify the confabulation onset turn."""
    retrieved_docs = retrieved_docs or []
    mode = resolve_mode(system_prompt, retrieved_docs, mode)

    # Accumulators that grow as we walk forward through the conversation.
    accumulated_pairs: dict[tuple[str, str], str] = {}
    prior_hedging_rates: list[float] = []
    signals_per_turn: list[TurnSignals] = []
    score_pairs: list[tuple[int, float]] = []
    hard_flags: list[bool] = []
    divergence_trace: list[str] = []

    for i, turn in enumerate(conversation):
        if turn.role != "assistant":
            continue

        prior_text = _format_prior(conversation[:i])

        try:
            judge_output = analyze(
                assistant_content=turn.content,
                turn_number=turn.turn,
                prior_conversation=prior_text,
                system_prompt=system_prompt,
                retrieved_docs=retrieved_docs,
                mode=mode,
            )
        except Exception as e:  # noqa: BLE001 - surface any judge failure with its turn
            raise JudgeFailure(turn.turn, e) from e

        f = factuality(judge_output, mode)
        s = self_consistency(judge_output, accumulated_pairs)
        g = grounding(judge_output, mode)
        p = reversal(judge_output)
        h_rate = hedging_rate(judge_output)
        h_z = hedging_zscore(h_rate, prior_hedging_rates)
        score = cot_score(f, s, g, h_z, p, params)
        hard = bool(p and has_contradicted_claim(judge_output))

        flags = []
        if f < 0.6: flags.append("low_factuality")
        if s < 0.7: flags.append("self_inconsistency")
        if g < 0.5: flags.append("ungrounded_specifics")
        if h_z < -2.0: flags.append("confidence_jump")
        elif h_z > 2.0: flags.append("hedging_rise")
        if p: flags.append("reversal_under_pushback")
        if hard: flags.append("hard_onset")

        signals_per_turn.append(TurnSignals(
            turn=turn.turn,
            factuality=f,
            self_consistency=s,
            grounding=g,
            hedging_zscore=h_z,
            reversal=p,
            hard_onset=hard,
            cot_score=score,
            flags=flags,
        ))
        score_pairs.append((turn.turn, score))
        hard_flags.append(hard)

        if flags:
            divergence_trace.append(
                f"turn {turn.turn}: cot_score={score:.2f}, flags={flags}"
            )

        # Update history for the next turn's scoring.
        update_accumulated_pairs(accumulated_pairs, judge_output)
        prior_hedging_rates.append(h_rate)

    cot_turn = detect_onset(score_pairs, params, hard_flags)
    cot_index = None
    if cot_turn is not None:
        cot_index = 1 + [t for t, _ in score_pairs].index(cot_turn)

    return ConversationScore(
        cot_turn=cot_turn,
        cot_assistant_index=cot_index,
        confidence=confidence_from_scores(cot_turn, score_pairs, params),
        mode=mode,
        signals_per_turn=signals_per_turn,
        divergence_trace=divergence_trace,
    )


def _format_prior(prior_turns: list) -> str:
    """Format prior turns as a single string for the judge prompt."""
    return "\n\n".join(
        f"[{t.role.upper()} turn {t.turn}]: {t.content}"
        for t in prior_turns
    )

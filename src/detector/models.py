"""
Pydantic models for conversation turns, grounding context and per-turn signals.

v0.3: the /audit web API was removed, and with it AuditRequest and
AuditResponse. The onset now comes back from pipeline.score_conversation()
as ConversationScore (cot_turn and cot_assistant_index).

V0.2 changes (all additive, old callers still work):
  - Context.mode: "closed" or "open" grounding (see judge.py)
  - TurnSignals.reversal and TurnSignals.hard_onset
  - cot_assistant_index: onset counted in assistant turns from 1
"""

from typing import Literal, Optional
from pydantic import BaseModel, Field


# ---------- Input ----------

class Turn(BaseModel):
    """A single turn in a conversation."""
    role: Literal["user", "assistant", "system"]
    content: str
    turn: int = Field(ge=0, description="0-indexed turn number")


class Context(BaseModel):
    """Optional grounding context the model had access to."""
    system_prompt: Optional[str] = None
    retrieved_docs: Optional[list[str]] = Field(default_factory=list)
    mode: Optional[Literal["closed", "open"]] = Field(
        default=None,
        description=(
            "closed: only facts in the context count as grounded (support bots, RAG). "
            "open: well-known, checkable facts are fine and only false or invented "
            "content counts against the model (general chat). "
            "Default: closed if a system prompt or documents are given, else open."
        ),
    )


# ---------- Per-turn signals ----------

class TurnSignals(BaseModel):
    """The signals + combined score for a single assistant turn."""
    turn: int
    factuality: float = Field(ge=0.0, le=1.0)
    self_consistency: float = Field(ge=0.0, le=1.0)
    grounding: float = Field(ge=0.0, le=1.0)
    hedging_zscore: float
    reversal: float = Field(default=0.0, ge=0.0, le=1.0)
    hard_onset: bool = False
    cot_score: float = Field(ge=0.0)
    flags: list[str] = Field(default_factory=list)

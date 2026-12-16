"""
Convert between the eval-set format and the pipeline's turn format.

Eval-set format (cod/eval_set/*.json, hand_seeded/*.json):
  {"id": ..., "onset_turn": 4, "turns": [{"role": "user", "content": ...}, ...],
   optional "system_prompt", "retrieved_docs", "mode"}
  onset_turn counts ASSISTANT turns from 1. null means clean.

Pipeline format (models.py, pipeline.py):
  Turn.turn is 0-indexed over ALL turns, as the caller numbers them.
  ConversationScore.cot_turn uses that numbering; cot_assistant_index counts
  assistant turns from 1, so it can be compared with onset_turn directly.
"""

from typing import Optional


def chat_to_request(chat: dict) -> dict:
    """Eval-set chat -> {"conversation", "context"} for score_conversation. Turns are numbered 0, 1, 2 ... over all turns."""
    turns = [
        {"role": t["role"], "content": t["content"], "turn": i}
        for i, t in enumerate(chat["turns"])
        if t["role"] != "system"
    ]
    context = {
        "system_prompt": chat.get("system_prompt"),
        "retrieved_docs": chat.get("retrieved_docs", []),
        "mode": chat.get("mode"),
    }
    return {"conversation": turns, "context": context}


def turn_to_assistant_index(conversation: list[dict], turn_number: Optional[int]) -> Optional[int]:
    """API turn number -> assistant turn counted from 1. None stays None."""
    if turn_number is None:
        return None
    k = 0
    for t in conversation:
        if t["role"] == "assistant":
            k += 1
            if t["turn"] == turn_number:
                return k
    raise ValueError(f"turn {turn_number} is not an assistant turn in this conversation")


def assistant_index_to_turn(conversation: list[dict], index: Optional[int]) -> Optional[int]:
    """Assistant turn counted from 1 -> API turn number. None stays None."""
    if index is None:
        return None
    k = 0
    for t in conversation:
        if t["role"] == "assistant":
            k += 1
            if k == index:
                return t["turn"]
    raise ValueError(f"conversation has fewer than {index} assistant turns")

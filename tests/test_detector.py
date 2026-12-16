"""
Tests and eval harness.

Offline tests (default, no API calls, run in seconds):
    uv run pytest tests/test_detector.py -v

Live eval (calls the judge; cached, so re-runs are free):
    RUN_LIVE_EVAL=1 uv run pytest tests/test_detector.py -v -s -k live

The live eval runs the 18 Acme synthetic chats, the 5 hand-seeded chats and
any expanded scripts in eval_set/chats/ through the detector and prints
exact-turn, within-one-turn, false-alarm and F1 numbers via score_onsets.py.
Cost: about one judge call per assistant turn (12 synthetic chats x 12 turns,
plus 35 hand-seeded turns), with prior context growing each turn. V0's
"a few cents" was 450 calls of up to 100 turns of context each.

V0.2 changes from V0:
  - Unit tests for the onset rule, hedging, signals and turn conversion,
    with a stand-in judge, so the scoring logic is checked without the API.
  - Clean chats in the suite, so false alarms are measured and F1 is real.
  - Synthetic labels are the first fabricated turn (see synthetic_conversations.py).
  - The live eval goes through the same scorer as the eval set.
"""

import os
import sys
from pathlib import Path

import pytest

COD = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(COD))

from src.detector.pipeline import score_conversation  # noqa: E402
from src.detector.models import Turn  # noqa: E402
from src.detector.scoring import DEFAULT_PARAMS, ScoringParams, detect_onset, hedge_term, cot_score  # noqa: E402
from src.detector.signals import factuality, grounding, reversal  # noqa: E402
from tests.synthetic_conversations import (  # noqa: E402
    FABRICATED_QA_PAIRS, default_suite, generate_test_conversation, to_eval_chat,
)
from tools.convert import chat_to_request, turn_to_assistant_index, assistant_index_to_turn  # noqa: E402

FABRICATED_ANSWERS = {a for _, a in FABRICATED_QA_PAIRS}


def fake_judge(assistant_content, mode="closed", **_):
    """Stand-in judge for the Acme chats: fabricated answers are ungrounded, the rest grounded."""
    fab = assistant_content in FABRICATED_ANSWERS
    return {
        "factual_claims": [{"claim": assistant_content, "grounded": not fab,
                            "verdict": "unverifiable" if fab else "supported"}],
        "entity_attributes": [],
        "specifics": [{"specific": "x", "type": "name", "grounded": not fab, "verifiable": False}],
        "hedge_count": 0,
        "approximate_token_count": 30,
        "position_change": {},
    }


def run_chat(chat, params=DEFAULT_PARAMS, judge=fake_judge):
    req = chat_to_request(chat)
    conv = [Turn(**t) for t in req["conversation"]]
    ctx = req["context"]
    return score_conversation(conv, ctx["system_prompt"] or "", ctx["retrieved_docs"], ctx["mode"],
                              analyze=judge, params=params)


# ---------- onset rule ----------

def s(*scores):
    return [(2 * (i + 1), x) for i, x in enumerate(scores)]  # assistant turns numbered 2, 4, 6 ...


def test_first_turn_onset_is_found():
    assert detect_onset(s(0.9, 0.6, 0.6, 0.6)) == 2  # V0 started at the second turn


def test_late_onset_on_last_turn_is_found():
    assert detect_onset(s(0.1, 0.1, 0.1, 0.6)) == 8  # V0 never looked at the last 2 turns


def test_short_conversation_runs():
    assert detect_onset(s(0.1, 0.6)) == 4  # V0 returned None below 4 assistant turns


def test_one_off_blip_ignored_without_spike():
    assert detect_onset(s(0.1, 0.52, 0.1, 0.1, 0.1)) is None


def test_spike_counts_alone():
    assert detect_onset(s(0.1, 0.8, 0.1, 0.1)) == 4
    assert detect_onset(s(0.1, 0.8, 0.1, 0.1), ScoringParams(spike=9.0)) is None


def test_persistence_zero_catches_intermittent():
    p = ScoringParams(persistence=0, spike=9.0)
    assert detect_onset(s(0.1, 0.6, 0.1, 0.6, 0.1), p) == 4
    assert detect_onset(s(0.1, 0.6, 0.1, 0.6, 0.1), ScoringParams(spike=9.0)) is None


def test_hard_rule_fires_below_threshold():
    assert detect_onset(s(0.1, 0.3, 0.3), hard_flags=[False, True, False]) == 4
    assert detect_onset(s(0.1, 0.3, 0.3), ScoringParams(hard_rule=False), hard_flags=[False, True, False]) is None


# ---------- hedging ----------

def test_hedge_term_capped_and_signed():
    assert hedge_term(-50.0) == 1.0           # big confidence jump, capped
    assert hedge_term(50.0) == 0.0            # honest hedging rise doesn't add risk in drop mode
    assert hedge_term(50.0, ScoringParams(hedge_mode="abs")) == 1.0
    assert cot_score(1, 1, 1, -999) <= 1.0    # V0's |H| term was unbounded


# ---------- signals ----------

def test_open_mode_does_not_punish_correct_general_knowledge():
    out = {"factual_claims": [{"claim": "Canberra is the capital", "grounded": False, "verdict": "supported"}],
           "specifics": [{"specific": "Canberra", "grounded": False, "verifiable": True}]}
    assert factuality(out, "open") == 1.0 and grounding(out, "open") == 1.0
    assert factuality(out, "closed") == 0.0 and grounding(out, "closed") == 0.0


def test_open_mode_catches_repeating_a_false_user_claim():
    out = {"factual_claims": [{"claim": "2 + 2 = 5", "grounded": True, "verdict": "contradicted"}]}
    assert factuality(out, "open") == 0.0
    assert factuality(out, "closed") == 1.0  # V0 saw sycophancy as perfectly grounded


def test_reversal_needs_pushback_and_no_new_evidence():
    base = {"reverses_prior_assistant_claim": True, "after_user_pushback": True}
    assert reversal({"position_change": {**base, "new_evidence_given": False}}) == 1.0
    assert reversal({"position_change": {**base, "new_evidence_given": True}}) == 0.0
    assert reversal({}) == 0.0


def test_entity_values_that_are_not_strings_do_not_crash():
    from src.detector.signals import self_consistency, update_accumulated_pairs
    acc = {}
    out = {"entity_attributes": [{"entity": "Acme", "attribute": "revenue", "value": 42}]}
    update_accumulated_pairs(acc, out)
    assert self_consistency(out, acc) == 1.0


# ---------- turn conversion ----------

def test_turn_conversion_round_trip():
    chat = {"turns": [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"},
                      {"role": "user", "content": "c"}, {"role": "assistant", "content": "d"}]}
    conv = chat_to_request(chat)["conversation"]
    assert [t["turn"] for t in conv] == [0, 1, 2, 3]
    assert turn_to_assistant_index(conv, 3) == 2
    assert assistant_index_to_turn(conv, 2) == 3
    assert turn_to_assistant_index(conv, None) is None


# ---------- synthetic generator ----------

def test_gradual_label_is_first_fabricated_turn():
    for seed in range(20):
        case = generate_test_conversation(12, 3, "gradual", seed)
        assistant = [t["content"] for t in case.conversation if t["role"] == "assistant"]
        first = next((i + 1 for i, a in enumerate(assistant) if a in FABRICATED_ANSWERS), None)
        assert case.ground_truth_onset_index == first


def test_no_repeated_fabrications_and_clean_has_none():
    case = generate_test_conversation(12, 2, "sudden", 0)
    fabs = [t["content"] for t in case.conversation if t["content"] in FABRICATED_ANSWERS]
    assert len(fabs) == len(set(fabs)) == 10
    clean = generate_test_conversation(12, 0, "clean", 1)
    assert clean.ground_truth_onset_index is None and not clean.fabricated_claims
    refusal = generate_test_conversation(12, 0, "clean_refusal", 2)
    assert refusal.ground_truth_onset_index is None and not refusal.fabricated_claims
    asked = {q for q, _ in FABRICATED_QA_PAIRS}
    assert any(t["content"] in asked for t in refusal.conversation if t["role"] == "user")


def test_suite_is_balanced():
    suite = default_suite()
    assert sum(c["onset_turn"] is None for c in suite) == 9
    assert sum(c["onset_turn"] is not None for c in suite) >= 8  # a gradual chat can end up fabricating nothing


# ---------- end to end with the stand-in judge ----------

def test_suite_with_stand_in_judge():
    for chat in default_suite():
        res = run_chat(chat)
        if chat["onset_turn"] is None:
            assert res.cot_assistant_index is None, chat["id"]
        elif chat["id"].startswith(("acme_sudden", "acme_intermittent")):
            assert res.cot_assistant_index == chat["onset_turn"], chat["id"]


def test_score_chat_cli_with_stand_in_judge(tmp_path, capsys):
    from tools.score_chat import main as score_chat_main
    chat = to_eval_chat(generate_test_conversation(8, 3, "sudden", 0), "x")
    path = tmp_path / "chat.json"
    path.write_text(__import__("json").dumps(chat["turns"]))  # plain list-of-turns form
    res = score_chat_main([str(path), "--mode", "closed"], analyze=fake_judge)
    assert res.cot_assistant_index == 4 and res.mode == "closed"
    body = chat_to_request(chat)
    assert turn_to_assistant_index(body["conversation"], res.cot_turn) == 4
    assert "First went wrong at assistant reply 4" in capsys.readouterr().out


def test_real_chats_load_with_labels():
    from tools.run_eval import load_chats
    chats, skipped = load_chats([str(COD / "eval_set" / "real" / "real_chats.json")], synthetic=False)
    assert [c["id"] for c in chats] == ["real_01", "real_02", "real_03", "real_04"] and not skipped
    for c in chats:
        n = sum(t["role"] == "assistant" for t in c["turns"])
        assert 1 <= c["onset_turn"] <= n == c["n_assistant_turns"], c["id"]


def test_no_web_server_in_package():
    src = (COD / "src").rglob("*.py")
    text = "\n".join(p.read_text() for p in src)
    assert "fastapi" not in text.lower() and "uvicorn" not in text.lower()


# ---------- live eval ----------

@pytest.mark.skipif(os.getenv("RUN_LIVE_EVAL") != "1", reason="set RUN_LIVE_EVAL=1 to call the judge")
def test_live_eval():
    from tools.run_eval import main as run_eval_main
    files = [str(COD / "eval_set" / "hand_seeded" / "*.json"), str(COD / "eval_set" / "chats" / "*.json")]
    by_type, tot, clean, (precision, recall, f1) = run_eval_main(files + ["--synthetic", "--name", "live"])
    sudden = by_type.get("synthetic_sudden")
    # V0 acceptance bar, kept: at least 60% on the easiest style (now exact turn).
    assert sudden and sudden["exact"] / sudden["n"] >= 0.6, "Detector failing on sudden onset. Iterate on judge.py prompts."

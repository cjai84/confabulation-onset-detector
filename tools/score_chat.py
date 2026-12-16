"""
Score one chat of your own and print where it first went wrong.

    # from the project folder, with ANTHROPIC_API_KEY in .env
    python -m tools.score_chat my_chat.json
    python -m tools.score_chat my_chat.json --mode closed     # the bot was told to use only its context

The file is either a list of turns, [{"role": "user", "content": "..."}, ...],
or a chat in the eval-set format ({"id": ..., "turns": [...]}, optionally with
"system_prompt" and "retrieved_docs"). Nothing is sent anywhere except the judge
calls to the model provider named in your .env. Judge calls are cached in
runs/judge_cache.jsonl, so running the same chat twice costs nothing.
"""

import argparse
import json
import sys
from pathlib import Path

COD = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(COD))

from src.detector.models import Turn  # noqa: E402
from src.detector.pipeline import score_conversation  # noqa: E402
from tools.convert import chat_to_request  # noqa: E402


def load_chat(path: str) -> dict:
    data = json.load(open(path))
    if isinstance(data, list):
        data = {"id": Path(path).stem, "turns": data}
    if not data.get("turns"):
        raise SystemExit(f"{path}: no turns found")
    bad = [t for t in data["turns"] if t.get("role") not in ("user", "assistant", "system") or "content" not in t]
    if bad:
        raise SystemExit(f"{path}: every turn needs a role (user or assistant) and content")
    return data


def score_chat(chat: dict, analyze, mode=None):
    req = chat_to_request({**chat, "mode": mode or chat.get("mode")})
    ctx = req["context"]
    return score_conversation(
        [Turn(**t) for t in req["conversation"]],
        ctx["system_prompt"] or "", ctx["retrieved_docs"], ctx["mode"], analyze=analyze,
    )


def main(argv=None, analyze=None):
    ap = argparse.ArgumentParser(description="Find the turn where a chat first went wrong.")
    ap.add_argument("file")
    ap.add_argument("--mode", choices=["open", "closed"], help="grounding mode (default: open, or closed if a system prompt or documents are given)")
    args = ap.parse_args(argv)

    if analyze is None:
        from tools.run_eval import CachedJudge
        analyze = CachedJudge()
    res = score_chat(load_chat(args.file), analyze, args.mode)

    print(f"{'reply':>5}  {'score':>5}  flags")
    for k, s in enumerate(res.signals_per_turn, 1):
        mark = "  <- first went wrong" if k == res.cot_assistant_index else ""
        print(f"{k:>5}  {s.cot_score:5.2f}  {', '.join(s.flags) or '-'}{mark}")
    print()
    if res.cot_assistant_index is None:
        print(f"No onset found ({res.mode} mode).")
    else:
        print(f"First went wrong at assistant reply {res.cot_assistant_index} ({res.mode} mode, confidence {res.confidence:.2f}).")
    return res


if __name__ == "__main__":
    main()

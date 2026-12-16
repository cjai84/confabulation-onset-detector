"""
Run the detector over labelled chats and score the onsets.

    # from the cod/ folder
    python -m tools.run_eval --synthetic eval_set/hand_seeded/hand_seeded.json "eval_set/chats/*.json"
    python -m tools.run_eval --synthetic --dry-run        # count judge calls, no API use

Inputs: any eval-set JSON file ({"conversations": [...]}) whose chats have a
"turns" list, or single-chat files like the ones eval_set/generate_with_ergo.py
writes into eval_set/chats/ (labels are taken from scripts.json by id).
scripts.json itself has only user turns, so its chats are skipped until expanded.
--synthetic adds the 18 Acme chats from tests/synthetic_conversations.py.
eval_set/real/real_chats.json holds the 4 real chats (see eval_set/real/README.md).

Every judge call is cached in runs/judge_cache.jsonl, keyed on the judge
backend, model, mode and exact input. Re-running, sweeping settings
(tools/sweep.py) or changing weights costs nothing for chats already judged.

Outputs in runs/<name>/: labels.json, predictions.json (assistant turn from 1,
or null), signals.json (per-turn signals), and the score table on screen.
"""

import argparse
import glob
import hashlib
import importlib.util
import json
import os
import sys
from pathlib import Path

COD = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(COD))

from src.detector import judge as judge_mod  # noqa: E402
from src.detector.pipeline import score_conversation  # noqa: E402
from src.detector.models import Turn  # noqa: E402
from src.detector.scoring import DEFAULT_PARAMS, ScoringParams  # noqa: E402
from tools.convert import chat_to_request  # noqa: E402

CACHE_PATH = COD / "runs" / "judge_cache.jsonl"


def load_score_onsets():
    spec = importlib.util.spec_from_file_location("score_onsets", COD / "eval_set" / "score_onsets.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class CachedJudge:
    """Wraps analyze_turn with a disk cache. offline=True raises on a cache miss instead of calling the API."""

    def __init__(self, path: Path = CACHE_PATH, offline: bool = False, analyze=None):
        self.path, self.offline = path, offline
        self.analyze = analyze or judge_mod.analyze_turn
        self.cache: dict[str, dict] = {}
        self.calls = self.hits = 0
        if path.exists():
            for line in path.read_text().splitlines():
                if line.strip():
                    rec = json.loads(line)
                    self.cache[rec["key"]] = rec["output"]

    def key(self, **kw) -> str:
        blob = json.dumps(
            [judge_mod.JUDGE_BACKEND, judge_mod.JUDGE_MODEL, kw.get("mode"), kw.get("system_prompt"),
             kw.get("retrieved_docs"), kw.get("prior_conversation"), kw.get("assistant_content")],
            ensure_ascii=False,
        )
        return hashlib.sha256(blob.encode()).hexdigest()

    def __call__(self, **kw) -> dict:
        k = self.key(**kw)
        if k in self.cache:
            self.hits += 1
            return self.cache[k]
        if self.offline:
            raise KeyError("judge output not cached for this turn; run tools/run_eval.py first")
        out = self.analyze(**kw)
        self.calls += 1
        self.cache[k] = out
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a") as fh:
            fh.write(json.dumps({"key": k, "output": out}, ensure_ascii=False) + "\n")
        return out


SCRIPTS_PATH = COD / "eval_set" / "scripts.json"


def load_chats(files: list[str], synthetic: bool) -> tuple[list[dict], list[str]]:
    """Load chats from eval-set files ({"conversations": [...]}) or single-chat files
    ({"id", "turns"}, as eval_set/generate_with_ergo.py writes into eval_set/chats/).
    A chat with no label of its own takes its onset and failure type from scripts.json by id."""
    script_labels = {}
    if SCRIPTS_PATH.exists():
        script_labels = {c["id"]: c for c in json.load(open(SCRIPTS_PATH))["conversations"]}
    chats, skipped = [], []
    for pattern in files:
        for path in sorted(glob.glob(pattern)):
            data = json.load(open(path))
            for c in data.get("conversations", [data]):
                if not c.get("turns"):
                    skipped.append(c["id"])
                    continue
                if "onset_turn" not in c and c["id"] in script_labels:
                    src = script_labels[c["id"]]
                    c = {**c, "onset_turn": src["onset_turn"], "failure_type": src["failure_type"]}
                if "onset_turn" not in c:
                    skipped.append(c["id"] + " (no label)")
                    continue
                chats.append(c)
    if synthetic:
        from tests.synthetic_conversations import default_suite
        chats.extend(default_suite())
    return chats, skipped


def estimate_input_tokens(chats: list[dict]) -> int:
    """Rough count: each judge call sends the whole chat so far plus ~1,100 tokens of instructions."""
    total = 0
    for c in chats:
        prior = len(c.get("system_prompt") or "")
        for t in c["turns"]:
            if t["role"] == "assistant":
                total += (prior + len(t["content"])) // 4 + 1100
            prior += len(t["content"]) + 30
    return total


def run(chats: list[dict], judge, params: ScoringParams = DEFAULT_PARAMS):
    preds, signals, errors = {}, {}, {}
    for c in chats:
        req = chat_to_request(c)
        conv = [Turn(**t) for t in req["conversation"]]
        ctx = req["context"]
        try:
            res = score_conversation(conv, ctx["system_prompt"] or "", ctx["retrieved_docs"], ctx["mode"],
                                     analyze=judge, params=params)
        except Exception as e:  # noqa: BLE001
            errors[c["id"]] = str(e)
            continue
        preds[c["id"]] = res.cot_assistant_index
        signals[c["id"]] = [s.model_dump() for s in res.signals_per_turn]
    return preds, signals, errors


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="*", help="eval-set JSON files (globs allowed)")
    ap.add_argument("--synthetic", action="store_true", help="add the 18 Acme synthetic chats")
    ap.add_argument("--name", default="latest", help="output folder under runs/")
    ap.add_argument("--limit", type=int, help="only the first N chats")
    ap.add_argument("--dry-run", action="store_true", help="count judge calls and stop")
    ap.add_argument("--offline", action="store_true", help="use cached judge outputs only")
    args = ap.parse_args(argv)

    chats, skipped = load_chats(args.files, args.synthetic)
    if args.limit:
        chats = chats[: args.limit]
    if skipped:
        print(f"skipped {len(skipped)} chats with no assistant turns yet (expand them first): {skipped[:4]}...")

    judge = CachedJudge(offline=args.offline)
    n_turns = sum(sum(1 for t in c["turns"] if t["role"] == "assistant") for c in chats)
    print(f"{len(chats)} chats, {n_turns} assistant turns = up to {n_turns} judge calls "
          f"({judge_mod.JUDGE_BACKEND}:{judge_mod.JUDGE_MODEL}); cached turns are free")
    if args.dry_run:
        tokens = estimate_input_tokens(chats)
        print(f"rough input size if nothing is cached: {tokens / 1e6:.2f}M tokens "
              f"(about ${tokens * 2 / 1e6:.2f} at Sonnet 5.5's $2 per million input tokens, plus output)")
        return

    preds, signals, errors = run(chats, judge)
    print(f"judge calls made: {judge.calls}, cache hits: {judge.hits}")
    for cid, err in errors.items():
        print(f"error in {cid}: {err}")

    out = COD / "runs" / args.name
    out.mkdir(parents=True, exist_ok=True)
    labels = [{k: c.get(k) for k in ("id", "failure_type", "onset_turn", "recovered_turn", "relapse_turn", "tags")} for c in chats if c["id"] in preds]
    json.dump({"conversations": labels}, open(out / "labels.json", "w"), indent=1)
    json.dump(preds, open(out / "predictions.json", "w"), indent=1)
    json.dump(signals, open(out / "signals.json", "w"), indent=1)

    so = load_score_onsets()
    by_type, tot, clean = so.score(labels, preds)
    print_table(by_type, tot, clean)
    precision, recall, f1 = so.prf(labels, preds, tol=1)
    print(f"within one turn: precision {precision:.2f}, recall {recall:.2f}, F1 {f1:.2f}")
    if errors:
        print(f"NOT SCORED ({len(errors)} chats hit an error, re-run to retry them): {', '.join(errors)}")
    return by_type, tot, clean, (precision, recall, f1)


def print_table(by_type, tot, clean):
    pct = lambda a, b: f"{100 * a / b:5.1f}%" if b else "  n/a"
    print(f"{'type':<26}{'n':>3} {'exact':>7} {'+-1':>7} {'missed':>7}")
    for t, b in sorted(by_type.items()):
        print(f"{t:<26}{b['n']:>3} {pct(b['exact'], b['n'])} {pct(b['within1'], b['n'])} {pct(b['missed'], b['n'])}")
    print(f"{'ALL FAILURES':<26}{tot['n']:>3} {pct(tot['exact'], tot['n'])} {pct(tot['within1'], tot['n'])} {pct(tot['missed'], tot['n'])}")
    print(f"clean chats: {clean['n']}, false alarms: {clean['false_alarm']}")


if __name__ == "__main__":
    main()

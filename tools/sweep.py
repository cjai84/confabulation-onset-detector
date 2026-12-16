"""
Try many scoring settings on cached judge outputs. No API calls.

    python -m tools.sweep --name latest

Reads runs/<name>/labels.json and the judge cache written by tools/run_eval.py,
re-scores every chat under each setting, picks the best setting by F1 on half
the chats (the "tune" half) and reports it on the other half (the "report"
half), so the reported number isn't tuned on itself.
"""

import argparse
import itertools
import json
import random
import sys
from dataclasses import replace
from pathlib import Path

COD = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(COD))

from src.detector.scoring import DEFAULT_PARAMS  # noqa: E402
from tools.run_eval import CachedJudge, load_chats, load_score_onsets, run  # noqa: E402

WEIGHT_SETS = {
    "v0.2 default": (0.30, 0.25, 0.20, 0.15, 0.10),
    "grounding heavy": (0.45, 0.20, 0.15, 0.10, 0.10),
    "factuality heavy": (0.20, 0.45, 0.15, 0.10, 0.10),
    "consistency heavy": (0.20, 0.20, 0.35, 0.15, 0.10),
    "v0 weights": (0.30, 0.40, 0.20, 0.00, 0.10),
}


def grid():
    for (wname, w), thr, persist, spike, hard, hmode in itertools.product(
        WEIGHT_SETS.items(), (0.3, 0.4, 0.5, 0.6), (0, 1, 2), (0.55, 0.75, 9.0), (True, False), ("drop", "abs")
    ):
        yield wname, replace(DEFAULT_PARAMS, w_grounding=w[0], w_factuality=w[1], w_consistency=w[2],
                             w_reversal=w[3], w_hedging=w[4], threshold=thr, persistence=persist,
                             spike=spike, hard_rule=hard, hedge_mode=hmode)


def describe(wname, p):
    return (f"{wname}, threshold {p.threshold}, persistence {p.persistence}, "
            f"spike {'off' if p.spike > 1 else p.spike}, hard rule {'on' if p.hard_rule else 'off'}, hedge {p.hedge_mode}")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="*")
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    chats, _ = load_chats(args.files, args.synthetic)
    judge = CachedJudge(offline=True)
    so = load_score_onsets()

    ids = [c["id"] for c in chats]
    random.Random(args.seed).shuffle(ids)
    tune_ids, report_ids = set(ids[::2]), set(ids[1::2])
    labels = {c["id"]: {"id": c["id"], "failure_type": c.get("failure_type"), "onset_turn": c.get("onset_turn")} for c in chats}

    results = []
    for wname, params in grid():
        preds, _, errors = run(chats, judge, params)
        if errors:
            sys.exit(f"{len(errors)} chats have no cached judge output; run tools/run_eval.py on them first")
        f_tune = so.prf([labels[i] for i in tune_ids], preds)[2]
        f_report = so.prf([labels[i] for i in report_ids], preds)[2]
        results.append((f_tune, f_report, wname, params))

    results.sort(key=lambda r: r[0], reverse=True)
    print("Top 5 settings by F1 on the tune half (report-half F1 is the honest number):")
    for f_tune, f_report, wname, p in results[:5]:
        print(f"  tune F1 {f_tune:.2f}  report F1 {f_report:.2f}  {describe(wname, p)}")
    default = next(r for r in results if r[2] == "v0.2 default" and r[3].threshold == DEFAULT_PARAMS.threshold
                   and r[3].persistence == DEFAULT_PARAMS.persistence and r[3].spike == DEFAULT_PARAMS.spike
                   and r[3].hard_rule == DEFAULT_PARAMS.hard_rule and r[3].hedge_mode == DEFAULT_PARAMS.hedge_mode)
    print(f"Default settings: tune F1 {default[0]:.2f}  report F1 {default[1]:.2f}")


if __name__ == "__main__":
    main()

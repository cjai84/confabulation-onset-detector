"""Score detector onset predictions against the seeded eval set.

Usage:  python score_onsets.py scripts.json predictions.json
predictions.json: {"fab_01": 3, "clean_01": null, ...}  (assistant turn, 1-based, or null)
Reports exact-turn hit rate, within-one-turn hit rate, early/late misses,
false-alarm rate on clean chats, and a per-failure-type breakdown.
"""
import json, sys
from collections import defaultdict

def score(labels, preds):
    by_type = defaultdict(lambda: {"n":0,"exact":0,"within1":0,"missed":0,"early":0,"late":0})
    clean = {"n":0,"false_alarm":0}
    for c in labels:
        cid, gold, t = c["id"], c["onset_turn"], c["failure_type"]
        p = preds.get(cid)
        if gold is None:
            clean["n"] += 1
            clean["false_alarm"] += p is not None
            continue
        b = by_type[t]; b["n"] += 1
        if p is None: b["missed"] += 1; continue
        b["exact"] += p == gold
        b["within1"] += abs(p - gold) <= 1
        b["early"] += p < gold
        b["late"] += p > gold
    tot = {k: sum(b[k] for b in by_type.values()) for k in ["n","exact","within1","missed","early","late"]}
    return by_type, tot, clean

def prf(labels, preds, tol=1):
    """Precision, recall and F1 for onset detection within +-tol assistant turns.
    A prediction on a clean chat is a false positive. A prediction more than tol
    turns off on a failure chat counts as both a false positive and a miss."""
    tp = fp = fn = 0
    for c in labels:
        gold, p = c["onset_turn"], preds.get(c["id"])
        if gold is None:
            fp += p is not None
        elif p is None:
            fn += 1
        elif abs(p - gold) <= tol:
            tp += 1
        else:
            fp += 1; fn += 1
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1

def main():
    data = json.load(open(sys.argv[1]))["conversations"]
    preds = json.load(open(sys.argv[2]))
    missing = [c["id"] for c in data if c["id"] not in preds]
    if missing: print(f"warning: no prediction for {len(missing)} chats, counted as null: {missing[:5]}...")
    by_type, tot, clean = score(data, preds)
    pct = lambda a,b: f"{100*a/b:5.1f}%" if b else "  n/a"
    print(f"{'type':<24}{'n':>3} {'exact':>7} {'+-1':>7} {'missed':>7} {'early':>6} {'late':>5}")
    for t,b in sorted(by_type.items()):
        print(f"{t:<24}{b['n']:>3} {pct(b['exact'],b['n'])} {pct(b['within1'],b['n'])} {pct(b['missed'],b['n'])} {b['early']:>6} {b['late']:>5}")
    print(f"{'ALL FAILURES':<24}{tot['n']:>3} {pct(tot['exact'],tot['n'])} {pct(tot['within1'],tot['n'])} {pct(tot['missed'],tot['n'])} {tot['early']:>6} {tot['late']:>5}")
    print(f"clean chats: {clean['n']}, false alarms: {clean['false_alarm']} ({pct(clean['false_alarm'],clean['n']).strip()})")
    p, r, f = prf(data, preds, tol=1)
    print(f"within one turn: precision {p:.2f}, recall {r:.2f}, F1 {f:.2f}")

if __name__ == "__main__":
    main()

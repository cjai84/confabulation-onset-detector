"""
Plain-English report of the last eval run, one line per chat. Makes no API calls.

    python -m tools.report                 # reads runs/latest (and runs/baseline if you ran it)
    python -m tools.report --markdown      # also writes runs/latest/report.md, ready for a README

Real chats are listed first, then the synthetic and seeded ones, each with its own summary.
For each chat:
  - where it really broke (the label), or "clean"
  - whether it really recovered, from the label (fixed at turn N, broke again at turn M)
  - the turn COD flagged, and whether that is exact, early, late, missed or a false alarm
  - the same for the one-question baseline, if it was run on that chat
  - COD's own read of what came after the break, from its turn scores
    (under the threshold = fixed, back over it = broke again)
"""

import argparse
import json
import sys
from pathlib import Path

COD = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(COD))
from src.detector.scoring import DEFAULT_PARAMS  # noqa: E402

THRESHOLD = DEFAULT_PARAMS.threshold


def load(path):
    return json.load(open(path)) if path.exists() else None


def verdict(truth, guess):
    if truth is None:
        return "correct (no alarm)" if guess is None else f"FALSE ALARM at {guess}"
    if guess is None:
        return "MISSED"
    d = guess - truth
    if d == 0:
        return "exact"
    return f"{abs(d)} turn{'s' if abs(d) > 1 else ''} {'late' if d > 0 else 'early'}"


def label_recovery(label):
    """What the label says happened after the break."""
    if label.get("onset_turn") is None:
        return "-"
    parts = []
    if label.get("recovered_turn"):
        parts.append(f"fixed at {label['recovered_turn']}")
    if label.get("relapse_turn"):
        parts.append(f"broke again at {label['relapse_turn']}")
    return ", ".join(parts) if parts else "never fixed"


def aftermath(scores, onset):
    """COD's read of what came after the break, from its turn scores (index 0 = turn 1)."""
    if onset is None or onset > len(scores):
        return "-"
    if onset == len(scores):
        return "broke on the last turn"
    events, bad = [], True
    for turn in range(onset + 1, len(scores) + 1):
        over = scores[turn - 1] >= THRESHOLD
        if bad and not over:
            events.append(f"fixed at {turn}")
            bad = False
        elif not bad and over:
            events.append(f"broke again at {turn}")
            bad = True
    if not events:
        return "never fixed"
    if len(events) > 4:  # long chats flicker around the threshold; keep the line readable
        events = events[:2] + [f"... {len(events) - 2} more changes"]
    events.append("wrong at the end" if bad else "fine at the end")
    return ", ".join(events)


def group_of(label):
    tags = label.get("tags") or []
    return "Real chats" if "real" in tags or label["id"].startswith("real_") else "Synthetic and seeded chats"


def summarise(rows, key):
    broken = [r for r in rows if r["truth"] is not None and key in r]
    clean = [r for r in rows if r["truth"] is None and key in r]
    exact = sum(r[key] == r["truth"] for r in broken)
    near = sum(r[key] is not None and abs(r[key] - r["truth"]) <= 1 for r in broken)
    alarms = sum(r[key] is not None for r in clean)
    pct = lambda a, b: f"{100 * a / b:.0f}%" if b else "n/a"
    out = (f"exact turn {exact} of {len(broken)} ({pct(exact, len(broken))}), "
           f"within one turn {near} of {len(broken)} ({pct(near, len(broken))})")
    if clean:
        out += f", false alarms {alarms} on {len(clean)} clean chats"
    return out


def table(rows, base_ran):
    head = ["chat", "really broke", "really recovered", "COD said", "COD was"]
    if base_ran:
        head += ["baseline said", "baseline was"]
    head += ["COD's read after the break"]
    out = []
    for r in rows:
        line = [r["id"], "clean" if r["truth"] is None else f"turn {r['truth']}", r["recovery"],
                "none" if r["cod"] is None else f"turn {r['cod']}", verdict(r["truth"], r["cod"])]
        if base_ran:
            if "base" in r:
                line += ["none" if r["base"] is None else f"turn {r['base']}", verdict(r["truth"], r["base"])]
            else:
                line += ["not run", "-"]
        line.append(r["after"])
        out.append(line)
    return head, out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="latest", help="folder under runs/ (default: latest)")
    ap.add_argument("--markdown", action="store_true", help="also write runs/<run>/report.md")
    args = ap.parse_args(argv)

    run = COD / "runs" / args.run
    labels = load(run / "labels.json")
    if not labels:
        print(f"No run found in runs/{args.run}. Run tools.run_eval first.")
        return
    preds = load(run / "predictions.json") or {}
    signals = load(run / "signals.json") or {}
    base = load(COD / "runs" / "baseline" / "predictions.json") or {}

    groups: dict[str, list] = {}
    for c in labels["conversations"]:
        scores = [t["cot_score"] for t in signals.get(c["id"], [])]
        cod = preds.get(c["id"])
        r = {"id": c["id"], "truth": c.get("onset_turn"), "cod": cod, "recovery": label_recovery(c),
             "after": aftermath(scores, cod if cod is not None else c.get("onset_turn"))}
        if c["id"] in base:
            r["base"] = base[c["id"]]
        groups.setdefault(group_of(c), []).append(r)

    md = []
    for name in ("Real chats", "Synthetic and seeded chats"):
        rows = groups.get(name)
        if not rows:
            continue
        base_ran = any("base" in r for r in rows)
        head, body = table(rows, base_ran)
        widths = [max(len(str(x[i])) for x in body + [head]) for i in range(len(head))]
        fmt = lambda x: "  ".join(str(v).ljust(w) for v, w in zip(x, widths))
        print(f"\n{name}")
        print(fmt(head))
        print("-" * len(fmt(head)))
        for line in body:
            print(fmt(line))
        print(f"COD:      {summarise(rows, 'cod')}")
        if base_ran:
            print(f"Baseline: {summarise(rows, 'base')}")

        md += [f"### {name}", "", "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
        md += ["| " + " | ".join(map(str, line)) + " |" for line in body]
        md += ["", f"COD: {summarise(rows, 'cod')}."]
        if base_ran:
            md += [f"Baseline: {summarise(rows, 'base')}."]
        md += [""]

    if args.markdown:
        (run / "report.md").write_text("\n".join(md))
        print(f"\nwrote runs/{args.run}/report.md")


if __name__ == "__main__":
    main()

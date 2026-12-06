"""Offline ablation from saved per-call replies: one sample vs. pooled samples vs. pooled + 2.3x.

Re-parses every logged model reply with the agent's own parser, groups samples per entity, and
compares (a) the expected error of a single sample, (b) the weighted median / pooled band
(agent.aggregate.combine, before the floor and widening), (c) the pooled band widened 2.3x.
Task-specific rules (growth recompute, revision/threshold/cohort labels) are NOT applied here.

    python ablation.py RUN_DIR [RUN_DIR ...]
"""
from __future__ import annotations

import json
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from baselines.vector_agent.aggregate import combine  # noqa: E402
from baselines.vector_agent.parse import parse_predictions  # noqa: E402

HERE = Path(__file__).resolve().parent
OUTCOMES = HERE / "outcomes"
UNITS = REPO / "units"
ALPHA, SCALE = 0.10, 2.3


def iscore(lo, hi, y):
    return (hi - lo) + (2 / ALPHA) * max(0.0, lo - y) + (2 / ALPHA) * max(0.0, y - hi)


def unit_samples(udir: Path, task: dict):
    ids = {r["entity_id"] for r in task["entities"]}
    t = task["target"]
    labels = t.get("labels") or task.get("labels") or []
    by = defaultdict(list)
    for call in sorted(udir.glob("call-*.json")):
        rec = json.loads(call.read_text())
        if not rec.get("reply"):
            continue
        for s in parse_predictions(rec["reply"], target_type=t["type"], labels=labels, entity_ids=ids,
                                   weight=1.0, source=call.name):
            by[s.entity_id].append(s)
    return by


def main(runs):
    acc = defaultdict(lambda: defaultdict(list))
    for run in runs:
        for udir in sorted(p for p in run.iterdir() if (p / "answer.json").exists()):
            unit = udir.name
            task = json.loads((UNITS / unit / "task.json").read_text())
            truth = json.loads((OUTCOMES / f"{unit}.json").read_text())["entities"]
            by = unit_samples(udir, task)
            r = defaultdict(list)
            for eid, ss in by.items():
                t = truth.get(eid)
                if not t:
                    continue
                r["samples"].append(len(ss))
                if t.get("label") is not None:
                    hits = [s.label == t["label"] for s in ss if s.label is not None]
                    if hits:
                        r["acc_single"].append(st.mean(hits))
                    fc = combine(ss, task["target"]["type"])
                    if fc and fc.label is not None:
                        r["acc_pooled"].append(fc.label == t["label"])
                y = t.get("value")
                pts = [s for s in ss if s.point is not None and s.lo is not None and s.hi is not None]
                if y is None or not pts or unit.startswith("t4-credit"):
                    continue
                y = float(y)
                r["mae_single"].append(st.mean(abs(s.point - y) for s in pts))
                r["cov_single"].append(st.mean(s.lo <= y <= s.hi for s in pts))
                r["is_single"].append(st.mean(iscore(s.lo, s.hi, y) for s in pts))
                fc = combine(pts, task["target"]["type"])
                if fc is None or fc.point is None:
                    continue
                p, lo, hi = fc.point, fc.lo, fc.hi
                r["mae_pooled"].append(abs(p - y))
                r["cov_pooled"].append(lo <= y <= hi)
                r["is_pooled"].append(iscore(lo, hi, y))
                wlo, whi = p - SCALE * (p - lo), p + SCALE * (hi - p)
                r["cov_wide"].append(wlo <= y <= whi)
                r["is_wide"].append(iscore(wlo, whi, y))
            for k, v in r.items():
                if v:
                    acc[unit][k].append(st.mean(v))
    keys = ["samples", "mae_single", "mae_pooled", "acc_single", "acc_pooled",
            "cov_single", "cov_pooled", "cov_wide", "is_single", "is_pooled", "is_wide"]
    print(f"{'unit':30s} " + " ".join(f"{k:>10s}" for k in keys))
    out = {}
    for unit, d in sorted(acc.items()):
        out[unit] = {k: st.mean(d[k]) for k in keys if d.get(k)}
        print(f"{unit:30s} " + " ".join(f"{out[unit][k]:10.3g}" if k in out[unit] else f"{'-':>10s}" for k in keys))
    (HERE / "ablation.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main([Path(a) for a in sys.argv[1:]])

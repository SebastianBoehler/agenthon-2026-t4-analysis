"""Quote audit for the technical report (Section 4.5).

Redraws the 30-quote sample from run 1 (random.Random(0)), checks that it matches the rated sample
in quote_audit_sample.json, and prints the rating counts with 95% Wilson intervals.

    python quote_audit.py
"""
from __future__ import annotations

import glob
import json
import math
import os
import random
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def draw() -> list[dict]:
    rows = []
    for f in sorted(glob.glob(str(HERE / "runs/run1/*/answer.json"))):
        unit = os.path.basename(os.path.dirname(f))
        for p in json.load(open(f))["entity_predictions"]:
            for c in p.get("claims", []):
                rows.append({"unit": unit, "entity": p["entity_id"], "doc": c["doc_id"], "claim": c["claim"]})
    print(f"{len(rows)} quotes in run 1")
    random.Random(0).shuffle(rows)
    return rows[:30]


def main() -> None:
    rated = json.load(open(HERE / "quote_audit_sample.json"))
    sample = draw()
    same = all((s["unit"], s["entity"], s["claim"]) == (r["unit"], r["entity"], r["claim"])
               for s, r in zip(sample, rated["claims"]))
    print("redrawn sample matches the rated sample:", same)
    counts = Counter(r["rating"] for r in rated["claims"])
    n = len(rated["claims"])
    for rating, k in counts.most_common():
        lo, hi = wilson(k, n)
        print(f"{rating:15s} {k:2d}/{n}  95% interval {lo:.2f}-{hi:.2f}")


if __name__ == "__main__":
    main()

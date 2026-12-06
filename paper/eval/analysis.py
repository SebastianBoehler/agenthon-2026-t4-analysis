"""All practice-unit numbers for the paper, from the three fresh runs of the submitted code.

Writes aggregate-only JSON (no outcome values) to the paper's data folder.

    python analysis.py run1 run2 run3
"""
from __future__ import annotations

import json
import math
import random
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(HERE))
from baselines.vector_agent.aggregate import combine  # noqa: E402
import ablation  # noqa: E402
import evaluate as E  # noqa: E402

ALPHA, SCALE = 0.10, 2.3
GRID = [round(0.5 + 0.1 * i, 1) for i in range(26)]
DOCUMENTED = {"t4-auction-btc-202411-us7", "t4-cpicomp-202410-us11", "t4-eps-growth-2024Q3-banks",
              "t4-eps-yoy-2023Q2-mixed", "t4-fomc-curve-20220728", "t4-fomc-curve-20240918",
              "t4-macrorev-20240930-us6"}


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"),) * 2
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def iscore(lo, hi, y):
    return E.interval_score(lo, hi, y)


def rows_with_bands(run: Path):
    """unit -> list of (point, raw_lo, raw_hi, y, naive_point) from the final answers."""
    out = defaultdict(list)
    for udir in sorted(p for p in run.iterdir() if (p / "answer.json").exists()):
        unit = udir.name
        if unit.startswith("t4-credit"):
            continue
        truth = json.loads((E.OUTCOMES / f"{unit}.json").read_text())["entities"]
        task = json.loads((E.UNITS / unit / "task.json").read_text())
        rows = {r["entity_id"]: r for r in task["entities"]}
        for p in json.loads((udir / "answer.json").read_text())["entity_predictions"]:
            t = truth.get(p["entity_id"])
            if not t or t.get("value") is None or p.get("point_forecast") is None or not p.get("interval"):
                continue
            pt, lo, hi = float(p["point_forecast"]), float(p["interval"]["lo"]), float(p["interval"]["hi"])
            rlo, rhi = pt - (pt - lo) / SCALE, pt + (hi - pt) / SCALE
            out[unit].append((pt, rlo, rhi, float(t["value"]), E.naive(unit, rows[p["entity_id"]])[0]))
    return out


def unit_is(rs, m):
    return st.mean(iscore(p - m * (p - lo), p + m * (hi - p), y) for p, lo, hi, y, _ in rs)


def main(runs):
    per_run = [E.score_run(r) for r in runs]
    bands = [rows_with_bands(r) for r in runs]
    units = sorted(set().union(*per_run))
    res = {"runs": len(runs), "units": {}}

    # ---- main table: per unit, mean and range over runs
    for u in units:
        rs = [r[u] for r in per_run if u in r]
        d = {"n": rs[0]["n"]}
        for k in ("mae", "mae_naive", "acc", "acc_naive", "rho", "rho_naive", "is", "is_raw"):
            vals = [r[k] for r in rs if r.get(k) is not None]
            if vals:
                d[k] = {"mean": st.mean(vals), "min": min(vals), "max": max(vals)}
        if "mae" in d and d["mae_naive"]["mean"] > 0:
            q = [r["mae_naive"] / (r["mae_naive"] + r["mae"]) for r in rs]
            d["point_quality"] = {"mean": st.mean(q), "min": min(q), "max": max(q)}
        res["units"][u] = d

    # ---- calibration: pooled over runs (entities x runs), Wilson CI, widths
    for u in units:
        pooled = [x for b in bands for x in b.get(u, [])]
        if not pooled:
            continue
        n = len(pooled)
        k_raw = sum(lo <= y <= hi for p, lo, hi, y, _ in pooled)
        k_wide = sum(p - SCALE * (p - lo) <= y <= p + SCALE * (hi - p) for p, lo, hi, y, _ in pooled)
        width = st.mean(hi - lo for p, lo, hi, y, _ in pooled)
        res["units"][u]["calib"] = {
            "n": n, "cov_raw": k_raw / n, "cov_raw_ci": wilson(k_raw, n),
            "cov_wide": k_wide / n, "cov_wide_ci": wilson(k_wide, n),
            "width_raw": width, "width_wide": SCALE * width,
            "is_ratio": unit_is(pooled, SCALE) / unit_is(pooled, 1.0),
            "documented_first_print": u in DOCUMENTED,
        }

    # ---- J(m) curves and leave-one-unit-out choice of m (on these fresh runs)
    cal_units = [u for u in units if "calib" in res["units"][u]]
    pooled = {u: [x for b in bands for x in b.get(u, [])] for u in cal_units}
    logr = {u: {m: math.log(unit_is(pooled[u], m) / unit_is(pooled[u], 1.0)) for m in GRID} for u in cal_units}
    res["J_curve"] = {u: logr[u] for u in cal_units}
    for u in cal_units:
        others = [v for v in cal_units if v != u and v in DOCUMENTED] or [v for v in cal_units if v != u]
        m_loo = min(GRID, key=lambda m: st.mean(logr[v][m] for v in others))
        res["units"][u]["calib"]["m_loo"] = m_loo
        res["units"][u]["calib"]["is_ratio_loo"] = math.exp(logr[u][m_loo])
    docs = [u for u in cal_units if u in DOCUMENTED]
    res["m_star_fresh_documented"] = min(GRID, key=lambda m: st.mean(logr[u][m] for u in docs))
    res["m_star_fresh_all"] = min(GRID, key=lambda m: st.mean(logr[u][m] for u in cal_units))

    # ---- ablation: single sample vs pooled; sample-count curve
    rng = random.Random(0)
    abl = defaultdict(lambda: defaultdict(list))
    kcurve = defaultdict(lambda: defaultdict(list))
    for run in runs:
        for udir in sorted(p for p in run.iterdir() if (p / "answer.json").exists()):
            unit = udir.name
            if unit.startswith("t4-credit"):
                continue
            task = json.loads((E.UNITS / unit / "task.json").read_text())
            truth = json.loads((E.OUTCOMES / f"{unit}.json").read_text())["entities"]
            by = ablation.unit_samples(udir, task)
            ent = []
            for eid, ss in by.items():
                t = truth.get(eid)
                pts = [s for s in ss if s.point is not None and s.lo is not None and s.hi is not None]
                if t and t.get("value") is not None and pts:
                    ent.append((pts, float(t["value"])))
            if not ent:
                continue
            for k in range(1, 10):
                draws = []
                for _ in range(20):
                    ae, isc = [], []
                    for pts, y in ent:
                        sub = rng.sample(pts, min(k, len(pts)))
                        fc = combine(sub, task["target"]["type"])
                        if fc is None or fc.point is None:
                            continue
                        p, lo, hi = fc.point, fc.lo, fc.hi
                        ae.append(abs(p - y))
                        isc.append(iscore(p - SCALE * (p - lo), p + SCALE * (hi - p), y))
                    if ae:
                        draws.append((st.mean(ae), st.mean(isc)))
                kcurve[unit][k].append((st.mean(a for a, _ in draws), st.mean(b for _, b in draws)))
    res["k_curve"] = {}
    for unit, d in kcurve.items():
        full = d[9]
        mae9 = st.mean(a for a, _ in full)
        is9 = st.mean(b for _, b in full)
        res["k_curve"][unit] = {k: {"mae_rel": st.mean(a for a, _ in v) / mae9 if mae9 else None,
                                    "is_rel": st.mean(b for _, b in v) / is9 if is9 else None}
                                for k, v in d.items()}
    out = REPO / "paper/data/practice.json"
    out.write_text(json.dumps(res, indent=1, default=float))
    print("wrote", out)
    for u in units:
        d = res["units"][u]
        c = d.get("calib", {})
        print(f"{E.UNIT_NAMES.get(u, u) if hasattr(E,'UNIT_NAMES') else u:32s} "
              f"q={d.get('point_quality',{}).get('mean',float('nan')):.2f} "
              f"acc={d.get('acc',{}).get('mean',float('nan')):.2f}/{d.get('acc_naive',{}).get('mean',float('nan')):.2f} "
              f"rho={d.get('rho',{}).get('mean',float('nan')):.2f}/{d.get('rho_naive',{}).get('mean',float('nan')):.2f} "
              f"cov {c.get('cov_raw',float('nan')):.2f}->{c.get('cov_wide',float('nan')):.2f} n={c.get('n')} "
              f"ISr={c.get('is_ratio',float('nan')):.2f} loo(m={c.get('m_loo')})={c.get('is_ratio_loo',float('nan')):.2f}")
    print("m* fresh documented", res["m_star_fresh_documented"], "all", res["m_star_fresh_all"])


if __name__ == "__main__":
    main([Path(a) for a in sys.argv[1:]])

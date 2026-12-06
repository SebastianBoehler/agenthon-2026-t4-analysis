"""Practice-unit evaluation for the technical report.

Scores saved agent answers against first-published outcomes and compares them with simple
naive references (no change / carry-forward / non-event label). Also recovers the band before
the 2.3x widening (exact inverse of agent.py's scaling) to compare raw and widened intervals.

    python evaluate.py RUN_DIR [RUN_DIR ...] [--json out.json]
"""
from __future__ import annotations

import argparse
import json
import math
import re
import statistics as st
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
OUTCOMES = HERE / "outcomes"
UNITS = REPO / "units"
ALPHA = 0.10
SCALE = 2.3
UNSCALED = {"t4-credit-event-2023"}  # probability bands are not widened


def interval_score(lo, hi, y):
    return (hi - lo) + (2 / ALPHA) * max(0.0, lo - y) + (2 / ALPHA) * max(0.0, y - hi)


def spearman(a, b):
    def ranks(x):
        order = sorted(range(len(x)), key=lambda i: x[i])
        r = [0.0] * len(x)
        i = 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and x[order[j + 1]] == x[order[i]]:
                j += 1
            for k in range(i, j + 1):
                r[order[k]] = (i + j) / 2
            i = j + 1
        return r
    ra, rb = ranks(a), ranks(b)
    ma, mb = st.mean(ra), st.mean(rb)
    num = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    den = math.sqrt(sum((x - ma) ** 2 for x in ra) * sum((y - mb) ** 2 for y in rb))
    return num / den if den else float("nan")


# ---------- naive references ----------

def _corpus_text(unit, doc_id):
    return json.loads((UNITS / unit / "corpus" / f"{doc_id}.json").read_text())["text"]


def naive_auction(unit, row):
    tenor = row["tenor"].split("-")[0] + "Y"
    lines = [l for l in _corpus_text(unit, f"TDIRECT_AUCTIONS_{tenor}_20241031").splitlines()
             if re.match(r"\d{4}-\d{2}-\d{2} \|", l)]
    return float(lines[-1].split("|")[4])


def naive_macrorev(unit, row):
    """Direction of the most recent revision of the same reference month (persistence)."""
    corpus = UNITS / unit / "corpus"
    sid, month = row["series_id"], row["ref_month"]
    for p in corpus.glob(f"ALFRED_{sid}_*.json"):
        hits = re.findall(rf"The {month} estimate was revised (UP|DOWN)", json.loads(p.read_text())["text"])
        if hits:
            return hits[-1].lower()
    return None


def naive(unit, row):
    """Returns (point, label) for the naive reference."""
    if unit.startswith("t4-auction"):
        return naive_auction(unit, row), None
    if unit.startswith("t4-cotpos"):
        return 0.0, None
    if unit.startswith("t4-cpicomp"):
        return float(row["latest_published_mom_pct"]), None
    if unit.startswith("t4-eps-growth"):
        return 0.0, None
    if unit.startswith("t4-eps-yoy"):
        return float(row["prior_year_q_eps"]), None
    if unit.startswith("t4-fomc"):
        return 0.0, None
    if unit.startswith("t4-credit"):
        return None, "no_event"
    if unit.startswith("t4-macrorev"):
        return float(row["latest_precutoff_estimate"]), naive_macrorev(unit, row)
    if unit.startswith("t4-postearn"):
        return 0.0, "flat"
    raise KeyError(unit)


def momentum(unit, row):
    """Naive ranking for COT: the last four weeks' change persists."""
    return float(row["trailing_4wk_net_change_pct_oi"])


# ---------- scoring ----------

def score_run(run: Path) -> dict:
    out = {}
    for udir in sorted(p for p in run.iterdir() if (p / "answer.json").exists()):
        unit = udir.name
        truth = json.loads((OUTCOMES / f"{unit}.json").read_text())["entities"]
        task = json.loads((UNITS / unit / "task.json").read_text())
        rows = {r["entity_id"]: r for r in task["entities"]}
        ans = json.loads((udir / "answer.json").read_text())
        log = (udir / "log.txt").read_text() if (udir / "log.txt").exists() else ""
        rec = {"n": 0, "abs_err": [], "abs_err_naive": [], "label_hit": [], "label_hit_naive": [],
               "cover": [], "cover_raw": [], "is": [], "is_raw": [], "pred": [], "y": [], "mom": [],
               "degraded": 0}
        for p in ans["entity_predictions"]:
            eid = p["entity_id"]
            t = truth.get(eid)
            if t is None:
                continue
            rec["n"] += 1
            if "degraded" in json.dumps(p.get("claims", "")) or "degraded" in str(p.get("note", "")):
                rec["degraded"] += 1
            npt, nlab = naive(unit, rows[eid])
            y = t.get("value")
            if t.get("label") is not None and p.get("label") is not None:
                rec["label_hit"].append(p["label"] == t["label"])
                if nlab is not None:
                    rec["label_hit_naive"].append(nlab == t["label"])
            if y is None or p.get("point_forecast") is None:
                continue
            y, pt = float(y), float(p["point_forecast"])
            rec["abs_err"].append(abs(pt - y))
            if npt is not None:
                rec["abs_err_naive"].append(abs(npt - y))
            rec["pred"].append(pt)
            rec["y"].append(y)
            if unit.startswith("t4-cotpos"):
                rec["mom"].append(momentum(unit, rows[eid]))
            iv = p.get("interval")
            if iv and not unit.startswith("t4-credit"):
                lo, hi = float(iv["lo"]), float(iv["hi"])
                s = 1.0 if unit in UNSCALED else SCALE
                rlo, rhi = pt - (pt - lo) / s, pt + (hi - pt) / s
                rec["cover"].append(lo <= y <= hi)
                rec["cover_raw"].append(rlo <= y <= rhi)
                rec["is"].append(interval_score(lo, hi, y))
                rec["is_raw"].append(interval_score(rlo, rhi, y))
        m = lambda xs: st.mean(xs) if xs else None
        summ = {
            "n": rec["n"],
            "degraded": rec["degraded"] or len(re.findall(r"degraded", log)) and rec["degraded"],
            "mae": m(rec["abs_err"]), "mae_naive": m(rec["abs_err_naive"]),
            "acc": m(rec["label_hit"]), "acc_naive": m(rec["label_hit_naive"]),
            "cov": m(rec["cover"]), "cov_raw": m(rec["cover_raw"]),
            "is": m(rec["is"]), "is_raw": m(rec["is_raw"]),
        }
        if unit.startswith("t4-cotpos"):
            summ["rho"] = spearman(rec["pred"], rec["y"])
            summ["rho_naive"] = spearman(rec["mom"], rec["y"])
        out[unit] = summ
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", type=Path)
    ap.add_argument("--json", type=Path)
    a = ap.parse_args()
    per_run = [score_run(r) for r in a.runs]
    units = sorted(set().union(*per_run))
    table = {}
    for u in units:
        rs = [r[u] for r in per_run if u in r]
        keys = [k for k in rs[0] if k not in ("n",)]
        agg = {"n": rs[0]["n"], "runs": len(rs)}
        for k in keys:
            vals = [r[k] for r in rs if r.get(k) is not None and not (isinstance(r[k], float) and math.isnan(r[k]))]
            if vals:
                agg[k] = {"mean": st.mean(vals), "min": min(vals), "max": max(vals)}
        table[u] = agg
    def f(d, k, fmt="{:.3g}"):
        v = d.get(k)
        return "-" if v is None else fmt.format(v["mean"]) + (f" [{fmt.format(v['min'])},{fmt.format(v['max'])}]" if v["min"] != v["max"] else "")
    print(f"{'unit':32s} n  {'MAE':>22s} {'MAE naive':>10s} {'acc':>16s} {'acc naive':>9s} {'cov raw':>8s} {'cov':>8s} {'IS raw':>9s} {'IS':>9s}")
    for u, d in table.items():
        print(f"{u:32s} {d['n']:2d} {f(d,'mae'):>22s} {f(d,'mae_naive'):>10s} {f(d,'acc','{:.2f}'):>16s} "
              f"{f(d,'acc_naive','{:.2f}'):>9s} {f(d,'cov_raw','{:.2f}'):>8s} {f(d,'cov','{:.2f}'):>8s} "
              f"{f(d,'is_raw'):>9s} {f(d,'is'):>9s}" + (f"  rho {f(d,'rho','{:.2f}')} naive {f(d,'rho_naive','{:.2f}')}" if 'rho' in d else ""))
    if a.json:
        a.json.write_text(json.dumps({"per_run": per_run, "table": table}, indent=1))


if __name__ == "__main__":
    main()

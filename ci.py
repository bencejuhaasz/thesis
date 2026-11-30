from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t as _t

import significance as sig


def t_crit(n, level=0.95):
    return float(_t.ppf(0.5 + level / 2, max(n - 1, 1)))


def run_ci(d: pd.DataFrame, level=0.95) -> dict:
    out = {}
    for k in sig.TARGETS:
        arr = sig.metric_arrays(d, k, "pMAE")
        if arr is None:
            continue
        _, ae, t = arr
        n = len(t)
        tc = t_crit(n, level)
        v, se, _ = sig.ratio_stats(ae, t)
        out[f"{k}_pMAE_CI_low"], out[f"{k}_pMAE_CI_high"] = round(v - tc * se, 1), round(v + tc * se, 1)
        med = np.array([np.median(np.delete(t, j)) for j in range(n)])
        bg = np.abs(med - t)
        if bg.sum() > 0:
            R = ae.sum() / bg.sum()
            u = ae - R * bg
            se = math.sqrt((u ** 2).sum() / (n * (n - 1))) / bg.mean()
            out[f"{k}_skill"] = round(1 - R, 3)
            out[f"{k}_skill_CI_low"], out[f"{k}_skill_CI_high"] = round(1 - R - tc * se, 3), round(1 - R + tc * se, 3)
            out[f"{k}_guess_pMAE"] = round(100 * bg.sum() / t.sum(), 2)
    return out


def ci_table(runs: list[str], results: Path, level=0.95) -> pd.DataFrame:
    rows = []
    for r in runs:
        s = pd.read_csv(results / r / "summary.csv")
        if "run" not in s.columns:
            s.insert(0, "run", r)
        for _, row in s.iterrows():
            d = sig.load_group(results / r / "results.jsonl", row["dataset"], row["model"],
                               row["prompt"], row.get("output", "?") or "?")
            rows.append({**row.to_dict(), **run_ci(d, level)})
    return pd.DataFrame(rows).set_index("run")

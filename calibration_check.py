from __future__ import annotations

import json
from pathlib import Path

import numpy as np

RUN = Path(__file__).resolve().parent / "results" / "n50_s42_gemini_flash_lite_pre" / "results.jsonl"
DATASETS = ["acetada", "nutrition5k", "omnifood8k"]


def pmae(p, t):
    return 100 * np.abs(p - t).sum() / t.sum()


def load(dataset: str):
    by = {}
    for line in RUN.open():
        r = json.loads(line)
        if not r.get("parse_ok") or r.get("dataset") != dataset:
            continue
        pv, tv = r["pred"].get("kcal"), (r.get("gt") or {}).get("kcal")
        if pv is not None and tv is not None:
            by.setdefault(r["sample_id"], ([], tv))[0].append(float(pv))
    keys = sorted(by)
    return (np.array([float(np.mean(by[k][0])) for k in keys]),
            np.array([by[k][1] for k in keys]))


def loo_linear(p, t):
    out = np.empty_like(p)
    for i in range(len(p)):
        m = np.arange(len(p)) != i
        a, b = np.polyfit(p[m], t[m], 1)
        out[i] = a * p[i] + b
    return out


print(f"{'dataset':12s} {'n':>3s} {'kcal bias%':>10s} {'pMAE raw':>9s} {'pMAE LOO linear':>16s}")
for ds in DATASETS:
    p, t = load(ds)
    print(f"{ds:12s} {len(t):3d} {100 * (p - t).sum() / t.sum():10.1f} {pmae(p, t):9.1f} "
          f"{pmae(loo_linear(p, t), t):16.1f}")

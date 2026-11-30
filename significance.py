from __future__ import annotations

import json
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t as _student_t

HERE = Path(__file__).resolve().parent
TARGETS = ["kcal", "mass_g", "carb_g", "protein_g", "fat_g"]
GROUP = ["dataset", "model_label", "prompt_variant", "output_mode"]

P_METHOD = "Student t, df = n - 1"


def p_two_sided(z, n):
    return float(2 * _student_t.sf(abs(z), max(n - 1, 1)))


def read_summaries(paths: list[str]) -> pd.DataFrame:
    frames = []
    for s in paths:
        p = Path(s)
        df = pd.read_csv(p, dtype=str, keep_default_na=False)
        if "run" not in df.columns:
            df.insert(0, "run", p.resolve().parent.name)
        df["_source"] = str(p)
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def results_path(run: str, source: str, results_dir: Path) -> Path | None:
    for c in (results_dir / run / "results.jsonl", Path(source).resolve().parent / "results.jsonl"):
        if c.exists():
            return c
    return None


def manifest_view(res: Path) -> str | None:
    mans = sorted(res.parent.glob("manifest_*.json"))
    return json.loads(mans[-1].read_text()).get("dfood_views") if mans else None


def unit_of(dataset: str, sid, view: str | None) -> str:
    s = str(sid)
    if dataset != "dfood_tj":
        return s
    nums = [int(x) for x in re.findall(r"\d+", s.split("#")[0])]
    if not nums:
        return s
    meal = min(nums)
    if len(nums) == 1 and view == "oblique":
        meal -= 1
    return str(meal)


_CACHE: dict = {}


def load_group(res: Path, dataset, model, prompt, output) -> pd.DataFrame | None:
    if res not in _CACHE:
        rows = [json.loads(l) for l in res.open() if l.strip()]
        df = pd.DataFrame(rows)
        for c in ("prompt_variant", "output_mode"):
            df[c] = df[c].fillna("?") if c in df else "?"
        if "repeat" not in df:
            df["repeat"] = 0
        df = df.drop_duplicates(GROUP + ["sample_id", "repeat"], keep="last")
        _CACHE[res] = (df, manifest_view(res))
    df, view = _CACHE[res]
    g = df[(df["dataset"] == dataset) & (df["model_label"] == model)
           & (df["prompt_variant"] == prompt) & (df["output_mode"] == output)]
    if g.empty:
        return None
    lat = g.groupby(g["sample_id"].astype(str))["latency_s"].mean() if "latency_s" in g else None
    recs = {}
    for _, r in g.iterrows():
        sid = str(r["sample_id"])
        d = recs.setdefault(sid, {"n_calls": 0, "n_ok": 0})
        ok = bool(r["parse_ok"])
        d["n_calls"] += 1
        d["n_ok"] += int(ok)
        pred, gt = (r["pred"] or {}) if ok else {}, r["gt"] or {}
        for k in TARGETS:
            tv = gt.get(k)
            if tv is None:
                continue
            pv = pred.get(k)
            if ok and pv is None:
                continue
            d[f"t_{k}"] = float(tv)
            d.setdefault(f"z_{k}", []).append(float(pv) if ok else 0.0)
            if ok:
                d.setdefault(f"p_{k}", []).append(float(pv))
    out = pd.DataFrame({sid: {k: (float(np.mean(v)) if isinstance(v, list) else v)
                              for k, v in d.items()} for sid, d in recs.items()}).T
    for k in TARGETS:
        if f"p_{k}" not in out:
            out = out.drop(columns=[c for c in (f"z_{k}", f"t_{k}") if c in out])
    if lat is not None:
        out["latency_s"] = lat.reindex(out.index)
    out.index.name = "sample_id"
    out["unit"] = [unit_of(dataset, s, view) for s in out.index]
    return out


def ratio_stats(x: np.ndarray, t: np.ndarray):
    n = len(t)
    R = x.sum() / t.sum()
    u = x - R * t
    se = 100 * math.sqrt((u ** 2).sum() / (n * (n - 1))) / t.mean() if n > 1 else float("nan")
    return 100 * R, se, u


def metric_arrays(d: pd.DataFrame, k: str, kind: str):
    sub = d[[f"p_{k}", f"t_{k}"]].dropna() if f"p_{k}" in d and f"t_{k}" in d else None
    if sub is None or len(sub) < 3:
        return None
    p, t = sub[f"p_{k}"].to_numpy(float), sub[f"t_{k}"].to_numpy(float)
    x = np.abs(p - t) if kind == "pMAE" else p - t
    return sub.index, x, t


def metric_arrays_all(d: pd.DataFrame, k: str):
    sub = d[[f"z_{k}", f"t_{k}"]].dropna() if f"z_{k}" in d and f"t_{k}" in d else None
    if sub is None or len(sub) < 3:
        return None
    z, t = sub[f"z_{k}"].to_numpy(float), sub[f"t_{k}"].to_numpy(float)
    return sub.index, np.abs(z - t), t


def mname(k, kind):
    return f"{k}_pMAE%" if kind == "pMAE" else f"{k}_bias%"


def paired(dA: pd.DataFrame, dB: pd.DataFrame, k: str, kind: str, min_common: int):
    a, b = metric_arrays(dA, k, kind), metric_arrays(dB, k, kind)
    if a is None or b is None:
        return None
    ia, xa, ta = a
    ib, xb, tb = b
    ua = pd.DataFrame({"x": xa, "t": ta}, index=dA.loc[ia, "unit"].to_numpy())
    ub = pd.DataFrame({"x": xb, "t": tb}, index=dB.loc[ib, "unit"].to_numpy())
    ua = ua[~ua.index.duplicated()]
    ub = ub[~ub.index.duplicated()]
    common = ua.index.intersection(ub.index)
    if len(common) < min_common:
        return None
    ua, ub = ua.loc[common], ub.loc[common]
    same_t = np.isclose(ua["t"], ub["t"], rtol=1e-6, atol=1e-6)
    if not same_t.all():
        ua, ub = ua[same_t], ub[same_t]
        if len(ua) < min_common:
            return None
    t = ua["t"].to_numpy()
    vA = ratio_stats(ua["x"].to_numpy(), t)[0]
    vB = ratio_stats(ub["x"].to_numpy(), t)[0]
    dlt, se_d, _ = ratio_stats(ub["x"].to_numpy() - ua["x"].to_numpy(), t)
    z = dlt / se_d if se_d > 0 else (0.0 if abs(dlt) < 1e-9 else float("nan"))
    return {"n_common": len(t), "A": vA, "B": vB, "delta_pp": dlt, "SE_diff_paired": se_d,
            "p_paired": p_two_sided(z, len(t)) if z == z else float("nan")}


def stars(p):
    if p != p:
        return ""
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "." if p < 0.1 else ""

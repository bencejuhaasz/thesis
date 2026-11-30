from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

import prereg_tests as P
import significance as sig

HERE = Path(__file__).resolve().parent
ARMS = sorted({r for fam in P.FAMILIES.values() for A, B, _ in fam for r in (A, B)})
CFG_KEYS = ["max_image_side", "dfood_views", "omnifood_views", "omnifood_min_views"]


def manifests(run_dir: Path):
    return [json.loads(m.read_text()) for m in sorted(run_dir.glob("manifest_*.json"))]


def signature(run_dir: Path):
    res = run_dir / "results.jsonl"
    if not res.exists():
        return None
    df = sig.load_results(res)
    groups = df[sig.GROUP].drop_duplicates()
    if len(groups) != 1:
        return None
    g = tuple(groups.iloc[0])
    mans = manifests(run_dir)
    if not mans:
        return None
    m = mans[0]
    ds = g[0]
    model = next((x for x in m.get("models", []) if x.get("label") == g[1]), {})
    dcfg = m.get("datasets", {}).get(ds, {})
    cfg = {k: m.get(k) for k in CFG_KEYS}
    cfg.update({"model": model.get("model"), "extra": json.dumps(model.get("extra"), sort_keys=True),
                "prompt": dcfg.get("prompt"), "use_text": bool(dcfg.get("use_text", False))})
    if ds != "dfood_tj":
        cfg.pop("dfood_views")
    if ds != "omnifood8k":
        cfg.pop("omnifood_views"); cfg.pop("omnifood_min_views")
    return g, cfg


def preds(run_dir: Path, ds: str, view):
    df = sig.load_results(run_dir / "results.jsonl")
    df = df[(df["repeat"] == 0) & df["parse_ok"].astype(bool)]
    out = {}
    for _, r in df.iterrows():
        out[sig.unit_of(ds, r["sample_id"], view)] = (r["pred"] or {}, r["gt"] or {})
    return out


def excluded_units(final: str, results: Path):
    mans = manifests(results / final)
    g, _ = signature(results / final)
    ds = g[0]
    view = mans[0].get("dfood_views")
    order = []
    for s in mans[0]["datasets"][ds]["sample_ids"]:
        u = sig.unit_of(ds, s, view)
        if u not in order:
            order.append(u)
    lo = P.POS[ds][0]
    return set(order[: lo - 1]), ds, view


def pmae(p, t):
    return 100 * np.abs(p - t).sum() / t.sum()


def within_stats(P: np.ndarray, t: np.ndarray) -> dict:
    sd_w = np.sqrt(P.var(axis=1, ddof=1).mean())
    return {"meals": len(t), "within_SD": round(float(sd_w), 2),
            "within_%": round(float(100 * sd_w / t.mean()), 1),
            "pMAE_r0": round(float(pmae(P[:, 0], t)), 1), "pMAE_r1": round(float(pmae(P[:, 1], t)), 1)}


def main():
    results = HERE / "results"
    sigs = {}
    for d in sorted(results.iterdir()):
        if d.is_dir() and not d.name.startswith("final_") and "q80" not in d.name:
            s = signature(d)
            if s:
                sigs[d.name] = s

    rows, used = [], []
    for final in ARMS:
        g, cfg = signature(results / final)
        excl, ds, view = excluded_units(final, results)
        fp = preds(results / final, ds, view)
        cands = sorted((r for r, (g2, c2) in sigs.items() if g2 == g and c2 == cfg),
                       key=lambda r: sorted((results / r).glob("manifest_*.json"))[0].name)
        best, best_n = None, 0
        for c in cands:
            ep = preds(results / c, ds, view)
            n = sum(1 for u in excl if u in fp and u in ep)
            if n > best_n:
                best, best_n = c, n
        if best is None or best_n < 10:
            print(f"{final:30s} -> no usable earlier run")
            continue
        ep = preds(results / best, ds, view)
        units = sorted(u for u in excl if u in fp and u in ep)
        used.append({"final": final, "earlier": best, "meals": len(units)})
        print(f"{final:30s} -> {best} ({len(units)} meals)")
        for k in sig.TARGETS:
            pairs = [(fp[u][0].get(k), ep[u][0].get(k), fp[u][1].get(k), ep[u][1].get(k)) for u in units]
            pairs = [x for x in pairs if None not in x and np.isclose(x[2], x[3], rtol=1e-6, atol=1e-6)]
            if len(pairs) < 10:
                continue
            Pm = np.array([[x[0], x[1]] for x in pairs], float)
            t = np.array([x[2] for x in pairs], float)
            rows.append({"final": final, "earlier": best, "dataset": ds, "target": k, **within_stats(Pm, t)})
    out = HERE / "consistency_pairs"
    out.mkdir(exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(out / "consistency_pairs.csv", index=False)
    pd.DataFrame(used).to_csv(out / "pairs_used.csv", index=False)
    pd.set_option("display.width", 250)
    df["final"] = df["final"].str.replace("final_", "")
    print(df.drop(columns=["earlier"]).to_string(index=False))

if __name__ == "__main__":
    main()

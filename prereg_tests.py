from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t as _t

import significance as sig

HERE = Path(__file__).resolve().parent
POS = {"nutrition5k": (51, 250), "omnifood8k": (101, 300), "acetada": (51, 250),
       "dfood_tj": (351, 600), "snapme": (51, 250)}

FAMILIES = {
    "A": [(f"final_{d}_lite_macros", f"final_{d}_{o}_macros", "carb_g")
          for d in ("n5k", "omni", "acetada", "dfood") for o in ("sonnet", "sol")],
    "B": [("final_snapme_lite_macros", "final_snapme_lite_hint", k) for k in ("carb_g", "fat_g")],
    "C1": [("final_omni_lite_macros", "final_omni_lite_recipe", "fat_g")],
    "C2": [("final_omni_lite_macros", "final_omni_lite_recipe", "carb_g"),
           ("final_n5k_lite_macros", "final_n5k_lite_recipe", "carb_g")],
    "C3": [("final_omni_sol_macros", "final_omni_sol_recipe", "fat_g")],
}
FIRST_ROUND_DFOOD = ["both_dfood_tj_n50_s42_gemini_flash_lite_pre",
                     "overhead_dfood_tj_n50_s42_gemini_flash_lite_pre"]


def load_run(run: str, results: Path):
    res = results / run / "results.jsonl"
    r0 = json.loads(res.open().readline())
    ds = r0["dataset"]
    man = sorted((results / run).glob("manifest_*.json"))[0]
    view = sig.manifest_view(res)
    order = []
    for s in json.loads(man.read_text())["datasets"][ds]["sample_ids"]:
        u = sig.unit_of(ds, s, view)
        if u not in order:
            order.append(u)
    lo, hi = POS[ds]
    tested = set(order[lo - 1: hi])
    d = sig.load_group(res, ds, r0["model_label"], r0.get("prompt_variant") or "?",
                       r0.get("output_mode") or "?")
    return d[d["unit"].isin(tested)], ds, len(tested)


def test(dA, dB, k):
    a, b = sig.metric_arrays(dA, k, "pMAE"), sig.metric_arrays(dB, k, "pMAE")
    ua = pd.DataFrame({"x": a[1], "t": a[2]}, index=dA.loc[a[0], "unit"].to_numpy())
    ub = pd.DataFrame({"x": b[1], "t": b[2]}, index=dB.loc[b[0], "unit"].to_numpy())
    ua, ub = ua[~ua.index.duplicated()], ub[~ub.index.duplicated()]
    common = ua.index.intersection(ub.index)
    ua, ub = ua.loc[common], ub.loc[common]
    same = np.isclose(ua["t"], ub["t"], rtol=1e-6, atol=1e-6)
    ua, ub = ua[same], ub[same]
    t = ua["t"].to_numpy()
    n = len(t)
    dlt, se, _ = sig.ratio_stats(ub["x"].to_numpy() - ua["x"].to_numpy(), t)
    tc = float(_t.ppf(0.975, n - 1))
    return {"n_pairs": n, "pMAE_A": sig.ratio_stats(ua["x"].to_numpy(), t)[0],
            "pMAE_B": sig.ratio_stats(ub["x"].to_numpy(), t)[0], "delta_pp": dlt,
            "CI_lo": dlt - tc * se, "CI_hi": dlt + tc * se,
            "p": float(2 * _t.sf(abs(dlt / se), n - 1)) if se > 0 else float("nan")}


def holm(p: pd.Series) -> pd.Series:
    out = pd.Series(np.nan, index=p.index)
    q = p.dropna().sort_values()
    m, running = len(q), 0.0
    for i, (idx, val) in enumerate(q.items()):
        running = max(running, min(1.0, (m - i) * val))
        out[idx] = running
    return out


def main():
    results = HERE / "results"
    cache, rows = {}, []
    for fam, tests in FAMILIES.items():
        for A, B, k in tests:
            for r in (A, B):
                if r not in cache:
                    cache[r] = load_run(r, results)
            (dA, ds, npos), (dB, _, _) = cache[A], cache[B]
            rows.append({"family": fam, "dataset": ds, "A": A, "B": B, "target": k,
                         "tested_positions": npos, **test(dA, dB, k)})
    df = pd.DataFrame(rows)
    df["m"] = df.groupby("family")["p"].transform("size")
    df["p_holm"] = pd.concat([holm(g["p"]) for _, g in df.groupby("family")])
    df["significant"] = df["p_holm"] < 0.05
    out = HERE / "prereg_tests"
    out.mkdir(exist_ok=True)
    df.to_csv(out / "prereg_tests.csv", index=False)
    pd.set_option("display.width", 250)
    print(df.drop(columns="A").replace(r"^final_", "", regex=True).round(3).to_string(index=False))

    first = set()
    for run in FIRST_ROUND_DFOOD:
        res = results / run / "results.jsonl"
        view = sig.manifest_view(res)
        for line in res.open():
            r = json.loads(line)
            first.add(sig.unit_of(r["dataset"], r["sample_id"], view))
    fam = df[df["family"] == "A"].set_index("B")
    dA = cache["final_dfood_lite_macros"][0]
    dfood = ["final_dfood_sonnet_macros", "final_dfood_sol_macros"]
    for B in dfood:
        dB = cache[B][0]
        r = test(dA[~dA["unit"].isin(first)], dB[~dB["unit"].isin(first)], "carb_g")
        fam.loc[B, list(r)] = list(r.values())
    fam["p_holm"] = holm(fam["p"])
    print(f"\nfamily A without the {len(first & set(dA['unit']))} DFood-Tj meals of the first-round trial runs")
    print(fam.loc[dfood, ["n_pairs", "delta_pp", "CI_lo", "CI_hi", "p_holm"]].round(3).to_string())


if __name__ == "__main__":
    main()

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t as _t

import prereg_tests as P
import significance as sig

HERE = Path(__file__).resolve().parent

TARGETS = ["kcal", "mass_g", "carb_g", "protein_g", "fat_g"]
ARMS = sorted({r for fam in P.FAMILIES.values() for A, B, _ in fam for r in (A, B)})
OTHER = ["kcal", "mass_g", "protein_g", "fat_g"]
PAIRS = ([(f"final_{d}_lite_macros", f"final_{d}_{o}_macros", k)
          for d in ("n5k", "omni", "acetada", "dfood") for o in ("sonnet", "sol") for k in OTHER]
         + [(f"final_{d}_sonnet_macros", f"final_{d}_sol_macros", k)
            for d in ("n5k", "omni", "acetada", "dfood") for k in TARGETS])
OUTLIER = ("final_dfood_sonnet_macros", "2995", "fat_g")


def ci(v, se, n):
    h = float(_t.ppf(0.975, n - 1)) * se
    return v - h, v + h


def accuracy(run, d):
    rows = []
    for k in TARGETS:
        a = sig.metric_arrays(d, k, "pMAE")
        if a is None:
            continue
        idx = a[0]
        p = d.loc[idx, f"p_{k}"].to_numpy(float)
        t = d.loc[idx, f"t_{k}"].to_numpy(float)
        n = len(t)
        v, se, _ = sig.ratio_stats(np.abs(p - t), t)
        b, seb, _ = sig.ratio_stats(p - t, t)
        loo_med = np.array([np.median(np.delete(t, i)) for i in range(n)])
        third = np.digitize(t, np.quantile(t, [1 / 3, 2 / 3]))
        terc = [100 * (p[third == j] - t[third == j]).sum() / t[third == j].sum() for j in range(3)]
        lo, hi = ci(v, se, n)
        blo, bhi = ci(b, seb, n)
        za = sig.metric_arrays_all(d, k)
        n_all = len(za[2])
        va, sea, _ = sig.ratio_stats(za[1], za[2])
        alo, ahi = ci(va, sea, n_all)
        rows.append({"run": run, "target": k, "n": n, "n_calls": n_all,
                     "success_rate": n / n_all, "pMAE_all": va, "pMAE_all_lo": alo,
                     "pMAE_all_hi": ahi, "pMAE": v, "pMAE_lo": lo, "pMAE_hi": hi,
                     "bias%": b, "bias_lo": blo, "bias_hi": bhi,
                     "slope": np.polyfit(t, p, 1)[0],
                     "skill": 1 - np.abs(p - t).sum() / np.abs(loo_med - t).sum(),
                     "bias%_low3": terc[0], "bias%_mid3": terc[1], "bias%_high3": terc[2]})
    return rows


def main():
    results = HERE / "results"
    cache = {r: P.load_run(r, results) for r in ARMS}

    acc = pd.DataFrame([row for r in ARMS for row in accuracy(r, cache[r][0])])
    acc.insert(1, "dataset", acc["run"].map(lambda r: cache[r][1]))

    pairs = []
    for A, B, k in PAIRS:
        res = P.test(cache[A][0], cache[B][0], k)
        pairs.append({"dataset": cache[A][1], "A": A, "B": B, "target": k,
                      **{c: res[c] for c in ("n_pairs", "pMAE_A", "pMAE_B", "delta_pp", "CI_lo", "CI_hi")}})
    pairs = pd.DataFrame(pairs)

    ops = []
    for r in ARMS:
        d = cache[r][0]
        s = pd.read_csv(results / r / "summary.csv").iloc[0]
        lat = d["latency_s"].dropna() if "latency_s" in d else pd.Series(dtype=float)
        ops.append({"run": r, "dataset": cache[r][1], "calls": int(s["calls"]),
                    "api_fail": int(s["api_fail"]), "parse_fail": int(s["parse_fail"]),
                    "calls_tested": int(d["n_calls"].sum()),
                    "failed_tested": int((d["n_calls"] - d["n_ok"]).sum()),
                    "latency_mean_s": lat.mean(), "latency_p50_s": lat.median(),
                    "cost_per_1000_usd": 1000 * float(s["cost_usd"]) / float(s["calls"])})
    ops = pd.DataFrame(ops)

    out = HERE / "final_descriptive"
    out.mkdir(exist_ok=True)
    acc.to_csv(out / "accuracy.csv", index=False)
    pairs.to_csv(out / "pairs.csv", index=False)
    ops.to_csv(out / "ops.csv", index=False)

    run, sample, k = OUTLIER
    d = cache[run][0]
    _, x, t = sig.metric_arrays(d[d.index.astype(str) != sample], k, "pMAE")
    print(f"{run} {k} pMAE without meal {sample}: {sig.ratio_stats(x, t)[0]:.1f} (n = {len(t)})")

    pd.set_option("display.width", 250)
    for name, df in (("accuracy", acc), ("pairs", pairs), ("ops", ops)):
        print(f"\n{name}")
        print(df.replace(r"^final_", "", regex=True).round(2).to_string(index=False))


if __name__ == "__main__":
    main()

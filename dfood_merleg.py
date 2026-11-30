import json
import re
from pathlib import Path

import prereg_tests as P
import significance as sig

RESULTS = Path(__file__).resolve().parent / "results"
RUNS = {"Flash-Lite": "final_dfood_lite_macros", "Sonnet": "final_dfood_sonnet_macros",
        "Sol": "final_dfood_sol_macros"}
SCALE = re.compile("|".join([r"scale[^.]{0,60}?\d+(\.\d+)?\s*g",
                             r"\d+(\.\d+)?\s*g[^.]{0,40}scale",
                             r"scale (reading|showing|display)"]), re.I)
TARGETS = ["mass_g", "carb_g", "kcal"]

mentioned = {}
for name, run in RUNS.items():
    for line in (RESULTS / run / "results.jsonl").open():
        j = json.loads(line)
        if j.get("parse_ok") and SCALE.search((j.get("pred") or {}).get("description") or ""):
            mentioned.setdefault(str(j["sample_id"]), set()).add(name)

frames = {name: P.load_run(run, RESULTS)[0] for name, run in RUNS.items()}
tested = frames["Flash-Lite"].index.astype(str)
scale = set(tested) & set(mentioned)
print(f"tested {len(tested)}, scale {len(scale)}, no scale {len(tested) - len(scale)}")


def subsets(d):
    flag = d.index.astype(str).isin(list(scale))
    return {"all": d, "scale": d[flag], "no scale": d[~flag]}


print(f"\n{'model':11s} {'meals':9s} {'n':>4s} " + " ".join(f"{k:>8s}" for k in TARGETS))
for name, d in frames.items():
    for part, sub in subsets(d).items():
        cells = [f"{sig.ratio_stats(*sig.metric_arrays(sub, k, 'pMAE')[1:])[0]:8.1f}" for k in TARGETS]
        print(f"{name:11s} {part:9s} {len(sub):4d} " + " ".join(cells))

print("\ncarb_g, model - Flash-Lite (pp)")
base = subsets(frames["Flash-Lite"])
for name in ("Sonnet", "Sol"):
    other = subsets(frames[name])
    for part in base:
        r = P.test(base[part], other[part], "carb_g")
        print(f"{name:7s} {part:9s} n={r['n_pairs']:3d}  {r['delta_pp']:+5.1f} ({r['CI_lo']:+.1f}; {r['CI_hi']:+.1f})")

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
TOL = 0.5
MIN_KCAL = 20.0


def check_run(run: str, results: Path):
    last = {}
    for line in (results / run / "results.jsonl").open():
        r = json.loads(line)
        last[(str(r["sample_id"]), r.get("repeat", 0))] = r
    meals = items = mass_bad = energy_bad = meals_bad = 0
    flagged = []
    for (sid, _), r in last.items():
        if not r.get("parse_ok"):
            continue
        meals += 1
        bad_here = False
        for it in json.loads(r["text"])["items"]:
            w, kc, c, p, f = (float(it[k]) for k in ("estimated_weight_grams", "estimated_calories",
                                                      "estimated_carbohydrate_grams",
                                                      "estimated_protein_grams", "estimated_fat_grams"))
            items += 1
            m_bad = c + p + f > w
            e_bad = kc >= MIN_KCAL and abs(4 * c + 4 * p + 9 * f - kc) > TOL * kc
            mass_bad += m_bad
            energy_bad += e_bad
            if m_bad or e_bad:
                bad_here = True
                flagged.append({"run": run, "sample_id": sid, "item": it["name"],
                                "weight_g": w, "kcal": kc, "carb_g": c, "protein_g": p, "fat_g": f,
                                "kcal_from_macros": 4 * c + 4 * p + 9 * f,
                                "mass_rule": m_bad, "energy_rule": e_bad})
        meals_bad += bad_here
    return ({"run": run, "meals": meals, "items": items,
             "items_mass_rule": mass_bad, "items_energy_rule": energy_bad,
             "meals_with_flag": meals_bad,
             "meals_with_flag_%": 100 * meals_bad / meals}, flagged)


def main():
    results = HERE / "results"
    runs = sorted(p.name for p in results.glob("final_*"))
    summ, flags = [], []
    for run in runs:
        s, f = check_run(run, results)
        summ.append(s)
        flags.extend(f)
    out = HERE / "plausibility"
    out.mkdir(exist_ok=True)
    df = pd.DataFrame(summ)
    df.to_csv(out / "plausibility.csv", index=False)
    pd.DataFrame(flags).to_csv(out / "flagged_items.csv", index=False)
    pd.set_option("display.width", 250)
    df["run"] = df["run"].str.replace("final_", "")
    print(df.round(2).to_string(index=False))
    print(f"\nflagged items: {len(flags)}  ->  {out}/flagged_items.csv")


if __name__ == "__main__":
    main()

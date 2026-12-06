from __future__ import annotations

import csv
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent

DS5 = ("nutrition5k", "omnifood8k", "snapme", "acetada", "dfood")
GROUPS: list[tuple[str, list[tuple[str, str | None]]]] = [
    ("Előmérés: modellek (\\ref{tab:elomeres_modellek}.~táblázat)", [
        ("nutrition5k_macros_n50_s42", None),
        ("nutrition5k_flash38_macros_n50_s42", None),
        ("nutrition5k_gpt-luna_macros_n50_s42", None),
        ("nutrition5k_sol_macros_n50_s42", None),
        ("nutrition5k_claude-haiku-low_macros_n50_s42", None),
        ("nutrition5k_sonnet_macros_n50_s42", None),
        ("nutrition5k_claude-opus-low_macros_n50_s42", None),
        ("omnifood8k_allimage_n50_s42", None),
        ("omnifood8k_1image_flash38_n50_s42", None),
        ("omnifood8k_1image_gpt-luna_macros_n50_s42", None),
        ("omnifood8k_1image_sol_n50_s42", None),
        ("omnifood8k_1image_astra_n50_s42", None),
        ("omnifood8k_1image_claude-haiku-low_macros_n50_s42", None),
        ("omnifood8k_1image_sonnet_n50_s42", None),
        ("omnifood8k_1image_claude-opus-low_macros_n50_s42", None),
        ("snapme_lite_macros_n50_s42", None),
        ("snapme_flash38_macros_n50_s42", None),
        ("snapme_gpt-luna_macros_n50_s42", None),
        ("snapme_sol_macros_n50_s42", None),
        ("snapme_claude-haiku-low_macros_n50_s42", None),
        ("snapme_sonnet_macros_n50_s42", None),
        ("snapme_claude-opus-low_macros_n50_s42", None),
        ("acetada_lite_macros_n50_s42", None),
        ("acetada_flash38_macros_n50_s42", None),
        ("acetada_gpt-luna_macros_n50_s42", None),
        ("acetada_gpt-sol_macros_n50_s42", None),
        ("acetada_claude-haiku-low_macros_n50_s42", None),
        ("acetada_sonnet_macros_n50_s42", None),
        ("acetada_claude-opus-low_macros_n50_s42", None),
        ("dfood_lite_macros_oblique_n50_s42", None),
        ("dfood_flash38_macros_oblique_n50_s42", None),
        ("dfood_gpt-luna_macros_oblique_n50_s42", None),
        ("dfood_gpt-sol_macros_oblique_n50_s42", None),
        ("dfood_claude-haiku-low_macros_oblique_n50_s42", None),
        ("dfood_sonnet_macros_oblique_n50_s42", None),
        ("dfood_claude-opus-low_macros_oblique_n50_s42", None),
    ]),
    ("Előmérés: promptváltozatok (\\ref{tab:elomeres_promptok}.~táblázat)", [
        (f"{p}_lite_{v}{'_oblique' if p == 'dfood' else ''}_n50_s42", None)
        for p in DS5 for v in ("recipe", "anchor", "portion", "check", "recipecheck")
    ]),
    ("Előmérés: bemenet és feldolgozás (\\ref{tab:elomeres_eljarasok}.~táblázat)", [
        ("omnifood8k_1image_n50_s42", None),
        ("macros50_35", None),
        ("new_overhead_dfood_tj_n50_s42_gemini_flash_lite_pre", None),
        ("new_oblique_dfood_tj_n50_s42_gemini_flash_lite_pre", None),
        ("new_both_dfood_tj_n50_s42_gemini_flash_lite_pre", None),
        ("nutrition5k_lite_prep_n50_s42", None),
        ("nutrition5k_lite_preptextcalc_n50_s42", None),
        ("omnifood8k_lite_prep_n50_s42", None),
        ("omnifood8k_lite_preptextcalc_n50_s42", None),
        ("snapme_lite_prep_n50_s42", None),
        ("snapme_lite_preptextcalc_n50_s42", None),
        ("omnifood8k_allimage_density_n50_s42", None),
        ("dens50", None),
        ("new_both_dfood_tj_n350_s42_gemini_3.1_flash_lite_pre", None),
    ]),
    ("Előmérés: szöveges bemenet (\\ref{tab:elomeres_nutribench}.~táblázat) és SNAPMe-ételnévlista", [
        ("nutribench_natural_lite_n50_s42", None),
        ("nutribench_natural_38low_n50_s42", None),
        ("nutribench_natural_gpt-luna_n50_s42", None),
        ("nutribench_natural_sol_n50_s42", None),
        ("nutribench_natural_claude-haiku-low_n50_s42", None),
        ("nutribench_natural_sonnet_n50_s42", None),
        ("nutribench_natural_claude-opus-low_n50_s42", None),
        ("snapme_lite_hint_n50_s42", None),
        ("snapme_sol_hint_n50_s42", None),
        ("snapme_sonnet_hint_n50_s42", None),
    ]),
    ("Egyéb előmérések: megerősítő mérés, reasoning-szint, JPEG-minőség, kalibráció, konzisztencia", [
        ("omnifood8k_lite_macros_confirm_s42", None),
        ("omnifood8k_lite_recipe_confirm_s42", None),
        ("nutrition5k_sol_med_t1000_q80_n50_s42", None),
        ("n5k_lite_macros_q90_n50_s42", None),
        ("n5k_lite_macros_q80_n50_s42", None),
        ("n50_s42_gemini_flash_lite_pre", "omnifood8k"),
        ("n50_s42_gemini_flash_lite_pre", "nutrition5k"),
        ("n50_s42_gemini_flash_lite_pre", "acetada"),
        ("omnifood8k_1image_sol_recipe_n50_s42", None),
    ]),
    ("Döntési mérés", [(f"final_{r}", None) for r in (
        "n5k_lite_macros", "n5k_lite_recipe", "n5k_sonnet_macros", "n5k_sol_macros",
        "omni_lite_macros", "omni_lite_recipe", "omni_sonnet_macros", "omni_sol_macros",
        "omni_sol_recipe",
        "snapme_lite_macros", "snapme_lite_hint",
        "acetada_lite_macros", "acetada_sonnet_macros", "acetada_sol_macros",
        "dfood_lite_macros", "dfood_sonnet_macros", "dfood_sol_macros")]),
]

DATASET_HU = {"nutrition5k": "Nutrition5k", "omnifood8k": "OmniFood8k", "snapme": "SNAPMe",
              "acetada": "ACETADA", "dfood_tj": "DFood-Tj", "nutribench_natural": "NutriBench"}
VIEW_HU = {"overhead": "felülnézet", "oblique": "ferde"}
JPEG80 = {"nutrition5k_sol_med_t1000_q80_n50_s42", "n5k_lite_macros_q80_n50_s42"}


def run_dir(run: str) -> Path:
    return HERE / "results" / run


def settings(entry: dict) -> str:
    out = []
    if entry.get("temperature") is not None:
        out.append(f"temperature {str(entry['temperature']).replace('.', ',')}")
    extra = entry.get("extra") or {}
    if "reasoning_effort" in extra:
        out.append(f"reasoning: {extra['reasoning_effort']}")
    if "effort" in extra:
        out.append(f"effort: {extra['effort']}")
    level = (extra.get("thinking_config") or {}).get("thinking_level")
    if level:
        out.append(f"thinking: {level}")
    tokens = extra.get("max_tokens") or extra.get("max_completion_tokens")
    if tokens:
        out.append(f"max. {tokens} token")
    return ", ".join(out)


def describe(run: str, ds_filter: str | None) -> dict:
    d = run_dir(run)
    recs = [json.loads(line) for line in (d / "results.jsonl").open()]
    recs = [r for r in recs if r.get("final", True)]
    if ds_filter:
        recs = [r for r in recs if r["dataset"] == ds_filter]
    manifests = [json.loads(p.read_text()) for p in sorted(d.glob("manifest_*.json"))]

    def one(key):
        return recs[0].get(key)

    label = one("model_label")
    entry = next(e for m in manifests for e in m["models"] if e["label"] == label)
    dataset, modality, n_img = one("dataset"), one("modality"), one("n_images") or 1
    views = one("image_views")
    jpeg = None if modality == "text" else 80 if run in JPEG80 else 90
    if modality == "text":
        inp = "szöveg"
    else:
        inp = "kép" if n_img == 1 else f"{n_img} kép"
        if dataset == "dfood_tj":
            if views is None:
                views = [manifests[0].get("dfood_views")]
            inp += " (" + ", ".join(VIEW_HU[v] for v in views) + ")"
        if modality == "image+text":
            inp += " + ételnévlista"
    ts = sorted(r["ts"][:10] for r in recs if r.get("ts"))
    date = ts[0] if ts[0] == ts[-1] else f"{ts[0]}--{ts[-1][5:]}"
    return {"run": run, "date": date,
            "dataset": DATASET_HU[dataset], "model": one("model"),
            "settings": ", ".join(filter(None, [jpeg and f"JPEG {jpeg}", settings(entry)])),
            "prompt": one("prompt_variant"), "input": inp,
            "meals": len({r["sample_id"] for r in recs})}


def tex_escape(s: str) -> str:
    return s.replace("_", "\\_")


def main() -> None:
    out = HERE / "config_table"
    out.mkdir(exist_ok=True)
    rows, seen, lines = [], set(), []
    for title, runs in GROUPS:
        group = [(r, f) for r, f in runs if (r, f) not in seen]
        lines.append(f"\\multicolumn{{8}}{{l}}{{\\textit{{{title}}}}} \\\\")
        for r, f in group:
            seen.add((r, f))
            row = {"id": len(rows) + 1, **describe(r, f), "group": title}
            rows.append(row)
            lines.append(" & ".join([str(row["id"]), row["date"], row["dataset"],
                                     f"\\texttt{{{row['model']}}}", row["settings"],
                                     tex_escape(row["prompt"]), row["input"],
                                     str(row["meals"])]) + " \\\\")
        lines.append("\\hline")
    with (out / "config_table.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (out / "config_table.tex").write_text("\n".join(lines) + "\n")
    print(f"{len(rows)} rows -> {out}")


if __name__ == "__main__":
    main()

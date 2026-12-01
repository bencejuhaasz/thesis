from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import re
import time
import unicodedata
from pathlib import Path

import numpy as np
from rapidfuzz import fuzz, process
from scipy.stats import t as student

import benchmark as B
import prereg_tests as P
import significance as sig

HERE = Path(__file__).resolve().parent
OUT = HERE / "recognition"
RESULTS = HERE / "results"
RUNS = {"nutrition5k": ["final_n5k_lite_macros", "final_n5k_sonnet_macros",
                        "final_n5k_sol_macros"],
        "dfood_tj": ["final_dfood_lite_macros", "final_dfood_sonnet_macros",
                     "final_dfood_sol_macros"],
        "snapme": ["final_snapme_lite_macros"],
        "acetada": ["final_acetada_lite_macros", "final_acetada_sonnet_macros",
                    "final_acetada_sol_macros"]}

BATCH = 25
MAIN_THRESHOLD = 85
THRESHOLDS = (80, 85, 90, 95)
MAPPERS = {
    "flash-lite": dict(label="gemini-flash-lite", provider="gemini",
                       model="gemini-3.5-flash-lite", temperature=0.1, extra={},
                       output_mode="schema", min_interval_s=6.0),
    "flash38": dict(label="gemini-3.8-flash-low", provider="gemini",
                    model="gemini-3.8-flash", temperature=None,
                    extra={"thinking_config": {"thinking_level": "low"}},
                    output_mode="schema", min_interval_s=12.0)}
MAIN_MAPPER = "flash38"
ROOTS = {"nutrition5k": "Nutrition5K", "dfood_tj": "DFood-Tj", "snapme": "snapme/snapme_cs_db",
         "acetada": "ACETADA/ACETADA-release"}


def suffix(mapper: str) -> str:
    return "" if mapper == "flash-lite" else f"_{mapper}"

PROMPT = """You map food item names to a fixed dictionary.

Dictionary (one entry per line):
{dictionary}

For each item name below, list every dictionary entry that the item names or unambiguously denotes. An item may correspond to several entries (for example a mixed dish) or to none. Use the entries exactly as written; do not invent new entries and do not add ingredients that the item name does not mention.

Items:
{items}

Return JSON: {{"mappings": [{{"item": "...", "entries": ["..."]}}]}}"""

SCHEMA = {"type": "object",
          "properties": {"mappings": {"type": "array", "items": {
              "type": "object",
              "properties": {"item": {"type": "string"},
                             "entries": {"type": "array", "items": {"type": "string"}}},
              "required": ["item", "entries"]}}},
          "required": ["mappings"]}


def clean(s) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", str(s))).strip().lower()


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="") as fh:
        return list(csv.DictReader(fh))


def tested_items() -> list[dict]:
    rows = []
    for ds, runs in RUNS.items():
        for run in runs:
            d = P.load_run(run, RESULTS)[0]
            tested = set(map(str, d.index[d["n_ok"] > 0]))
            last = {}
            for line in (RESULTS / run / "results.jsonl").open():
                r = json.loads(line)
                if r.get("pred") and str(r["sample_id"]) in tested:
                    last[str(r["sample_id"])] = r
            for sid in sorted(last):
                for item in last[sid]["pred"].get("item_names") or []:
                    if clean(item):
                        rows.append({"run": run, "dataset": ds, "sample_id": sid,
                                     "item": item, "name": clean(item)})
    return rows


def loader(folder: str):
    spec = importlib.util.spec_from_file_location(
        f"loader_{folder}", HERE / "dataset_loaders" / folder / "loader.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def cmd_dict(a) -> None:
    root = {ds: Path(a.data_dir) / r for ds, r in ROOTS.items()}
    _, ingr = loader("nutrition5k").load_nutrition5k(root["nutrition5k"])
    dfood = loader("dfood-tj")
    images, _ = dfood.load_fnutr(root["dfood_tj"])
    _id_key = dfood._id_key
    snap_items, _ = loader("snapme").load_snapme(root["snapme"])
    ace_meals, ace_items = loader("acetada").load_acetada(root["acetada"])

    ref = {ds: {} for ds in RUNS}
    for sid, name in zip(ingr["dish_id"], ingr["ingr_name"]):
        if clean(name):
            ref["nutrition5k"].setdefault(str(sid), set()).add(clean(name))
    for iid, names in zip(images["image_id"], images["food_names"]):
        if isinstance(names, str):
            ref["dfood_tj"][_id_key(iid)] = {clean(n) for n in names.split("; ") if clean(n)}
    for fn, name in zip(snap_items["filename"], snap_items["Food_Description"]):
        if isinstance(fn, str) and clean(name):
            ref["snapme"].setdefault(fn, set()).add(clean(name))
    for mi, name in zip(ace_items["meal_idx"], ace_items["name"]):
        if isinstance(name, str) and clean(name):
            sid = str(ace_meals.loc[mi, "before_filepath"])
            ref["acetada"].setdefault(sid, set()).add(clean(name))

    OUT.mkdir(exist_ok=True)
    items = tested_items()
    write_csv(OUT / "items.csv", items)
    rows = []
    for ds in RUNS:
        words = sorted(set().union(*ref[ds].values()))
        (OUT / f"dictionary_{ds}.txt").write_text("\n".join(words) + "\n")
        sids = sorted({r["sample_id"] for r in items if r["dataset"] == ds})
        rows += [{"dataset": ds, "sample_id": s, "name": n}
                 for s in sids for n in sorted(ref[ds][s])]
        print(f"{ds}: dictionary {len(words)} names; {len(sids)} tested meals, "
              f"{sum(len(ref[ds][s]) for s in sids)} reference names; "
              f"{sum(r['dataset'] == ds for r in items)} items, "
              f"{len({r['name'] for r in items if r['dataset'] == ds})} distinct")
    write_csv(OUT / "reference.csv", rows)


def batches(ds: str) -> list[list[str]]:
    names = sorted({r["name"] for r in read_csv(OUT / "items.csv") if r["dataset"] == ds})
    return [names[i:i + BATCH] for i in range(0, len(names), BATCH)]


def cmd_map(a) -> None:
    model, sfx = MAPPERS[a.mapper], suffix(a.mapper)
    manifest = {"started": time.strftime("%Y-%m-%dT%H:%M:%S"), "model": model,
                "batch": BATCH, "prompt": PROMPT, "schema": SCHEMA,
                "benchmark_sha256": hashlib.sha256(
                    (HERE / "benchmark.py").read_bytes()).hexdigest(),
                "dictionary_sha256": {}}
    done = set()
    log = OUT / f"mapping{sfx}.jsonl"
    if log.exists():
        for line in log.open():
            r = json.loads(line)
            if r["api_ok"]:
                done.add((r["dataset"], r["batch"], r["names_sha256"]))
    last_call: dict = {}
    for ds in RUNS:
        dictionary = (OUT / f"dictionary_{ds}.txt").read_text()
        manifest["dictionary_sha256"][ds] = hashlib.sha256(dictionary.encode()).hexdigest()
        bs = batches(ds)
        for i, names in enumerate(bs):
            h = hashlib.sha256("\n".join(names).encode()).hexdigest()
            if (ds, i, h) in done:
                continue
            prompt = PROMPT.format(dictionary=dictionary.strip(),
                                   items="\n".join(f"{k}. {n}" for k, n in
                                                   enumerate(names, 1)))
            r = B.call_with_retries(model, prompt, [], SCHEMA, last_call)
            r.pop("traceback", None)
            rec = {"dataset": ds, "batch": i, "names_sha256": h, "names": names,
                   "ts": time.strftime("%Y-%m-%dT%H:%M:%S"), **r}
            with log.open("a") as fh:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            print(f"{ds} {i + 1}/{len(bs)} {'ok' if r['api_ok'] else r['error']}")
    mpath = OUT / f"manifest{sfx}.json"
    runs = json.loads(mpath.read_text())["invocations"] if mpath.exists() else []
    mpath.write_text(json.dumps({"invocations": runs + [manifest]}, indent=2,
                                ensure_ascii=False))


def mapped_entries(mapper: str = "flash-lite") -> tuple[dict, dict]:
    out, stats = {}, {"names": 0, "by_text": 0, "by_position": 0, "missing": 0}
    for line in (OUT / f"mapping{suffix(mapper)}.jsonl").open():
        r = json.loads(line)
        if not r["api_ok"]:
            continue
        resp = json.loads(r["text"])["mappings"]
        by_text = {clean(m["item"]): m["entries"] for m in resp}
        for k, name in enumerate(r["names"]):
            stats["names"] += 1
            if name in by_text:
                out[(r["dataset"], name)] = by_text[name]
                stats["by_text"] += 1
            elif len(resp) == len(r["names"]):
                out[(r["dataset"], name)] = resp[k]["entries"]
                stats["by_position"] += 1
            else:
                out[(r["dataset"], name)] = []
                stats["missing"] += 1
    return out, stats


def ci(x, t) -> tuple[float, float, float]:
    v, se, _ = sig.ratio_stats(np.asarray(x, float), np.asarray(t, float))
    q = student.ppf(0.975, len(t) - 1)
    return v, v - q * se, v + q * se


def cmd_score(a) -> None:
    for mapper in MAPPERS:
        score(mapper)


def score(mapper: str) -> None:
    items = read_csv(OUT / "items.csv")
    ref: dict = {}
    for r in read_csv(OUT / "reference.csv"):
        ref.setdefault((r["dataset"], r["sample_id"]), set()).add(r["name"])
    words = {ds: (OUT / f"dictionary_{ds}.txt").read_text().split("\n")[:-1] for ds in RUNS}
    sfx = suffix(mapper)
    entries, pstats = mapped_entries(mapper)

    best = {}
    n_entries = n_exact = 0
    dstat = {ds: {"dataset": ds, "dictionary": len(words[ds]), "names": 0,
                  "names_no_entry": 0, "entries": 0, "entries_exact": 0} for ds in RUNS}
    for (ds, _), es in entries.items():
        dstat[ds]["names"] += 1
        dstat[ds]["names_no_entry"] += not es
        for e in es:
            n_entries += 1
            n_exact += clean(e) in words[ds]
            dstat[ds]["entries"] += 1
            dstat[ds]["entries_exact"] += clean(e) in words[ds]
            if (ds, clean(e)) not in best:
                m = process.extractOne(clean(e), words[ds], scorer=fuzz.token_sort_ratio)
                best[(ds, clean(e))] = (m[0], m[1])
    write_csv(OUT / f"datasets{sfx}.csv", list(dstat.values()))
    for d in dstat.values():
        print(f"{d['dataset']:12} dictionary {d['dictionary']:5}  item names {d['names']:5}  "
              f"no entry {d['names_no_entry']:5} ({100 * d['names_no_entry'] / d['names']:.1f}%)"
              f"  entries {d['entries']:5}, exact {d['entries_exact']}")
    print(f"item names: {pstats['names']} (matched to the answer by text "
          f"{pstats['by_text']}, by position {pstats['by_position']}, missing "
          f"{pstats['missing']}); returned entries: {n_entries}, equal to a dictionary "
          f"entry after cleaning: {n_exact} ({100 * n_exact / n_entries:.1f}%)")

    rows = []
    for thr in THRESHOLDS:
        for ds, runs in RUNS.items():
            for run in runs:
                meals: dict = {}
                for r in (r for r in items if r["run"] == run):
                    got = {best[(ds, clean(e))][0] for e in entries[(ds, r["name"])]
                           if best[(ds, clean(e))][1] >= thr}
                    m = meals.setdefault(r["sample_id"], {"items": 0, "correct": 0,
                                                          "covered": set()})
                    m["items"] += 1
                    m["correct"] += bool(got & ref[(ds, r["sample_id"])])
                    m["covered"] |= got & ref[(ds, r["sample_id"])]
                sids = sorted(meals)
                rec = ci([len(meals[s]["covered"]) for s in sids],
                         [len(ref[(ds, s)]) for s in sids])
                prec = ci([meals[s]["correct"] for s in sids],
                          [meals[s]["items"] for s in sids])
                rows.append({"threshold": thr, "run": run, "dataset": ds,
                             "meals": len(sids),
                             "reference_names": sum(len(ref[(ds, s)]) for s in sids),
                             "items": sum(meals[s]["items"] for s in sids),
                             "recall_%": round(rec[0], 1), "recall_lo": round(rec[1], 1),
                             "recall_hi": round(rec[2], 1),
                             "precision_%": round(prec[0], 1),
                             "precision_lo": round(prec[1], 1),
                             "precision_hi": round(prec[2], 1)})
    write_csv(OUT / f"scores{sfx}.csv", rows)
    for r in rows:
        if r["threshold"] == MAIN_THRESHOLD:
            print(f"{r['run']:28} meals {r['meals']:3}  recall {r['recall_%']:5.1f} "
                  f"({r['recall_lo']}; {r['recall_hi']})  precision {r['precision_%']:5.1f} "
                  f"({r['precision_lo']}; {r['precision_hi']})")
    for run in [r for rs in RUNS.values() for r in rs]:
        vals = [(r["recall_%"], r["precision_%"]) for r in rows if r["run"] == run]
        print(f"{run:28} thresholds {THRESHOLDS}: recall "
              f"{min(v[0] for v in vals)}-{max(v[0] for v in vals)}, precision "
              f"{min(v[1] for v in vals)}-{max(v[1] for v in vals)}")


def mapped_after_threshold(mapper: str) -> dict:
    words = {ds: (OUT / f"dictionary_{ds}.txt").read_text().split("\n")[:-1] for ds in RUNS}
    entries, _ = mapped_entries(mapper)
    out = {}
    for (ds, name), es in entries.items():
        kept = set()
        for e in es:
            m = process.extractOne(clean(e), words[ds], scorer=fuzz.token_sort_ratio)
            if m[1] >= MAIN_THRESHOLD:
                kept.add(m[0])
        out[(ds, name)] = kept
    return out


def cmd_agree(a) -> None:
    main, other = mapped_after_threshold(MAIN_MAPPER), mapped_after_threshold("flash-lite")
    items = read_csv(OUT / "items.csv")
    rows = []
    for ds in RUNS:
        names = sorted(n for d, n in main if d == ds)
        same = [main[(ds, n)] == other[(ds, n)] for n in names]
        occ = [main[(ds, r["name"])] == other[(ds, r["name"])]
               for r in items if r["dataset"] == ds]
        rows.append({"dataset": ds, "names": len(names),
                     "names_same_%": round(100 * sum(same) / len(same), 1),
                     "items": len(occ), "items_same_%": round(100 * sum(occ) / len(occ), 1)})
        print("  ".join(f"{k} {v}" for k, v in rows[-1].items()))
    write_csv(OUT / "agreement.csv", rows)
    types = []
    for ds in RUNS:
        names = sorted(n for d, n in main if d == ds)
        count = dict.fromkeys(["same", "same_empty", "flash_lite_only", "flash38_only", "flash_lite_more",
                               "flash38_more", "other"], 0)
        lite_only_2plus = 0
        for n in names:
            m, o = main[(ds, n)], other[(ds, n)]
            if m == o:
                k = "same" if m else "same_empty"
            elif o and not m:
                k = "flash_lite_only"
                lite_only_2plus += len(o) >= 2
            elif m and not o:
                k = "flash38_only"
            elif m < o:
                k = "flash_lite_more"
            elif o < m:
                k = "flash38_more"
            else:
                k = "other"
            count[k] += 1
        row = {"dataset": ds, "names": len(names)}
        row.update({f"{k}_%": round(100 * v / len(names), 1) for k, v in count.items()})
        row["flash_lite_only_2plus_%"] = round(100 * lite_only_2plus / max(count["flash_lite_only"], 1), 1)
        row["entries_per_name_flash_lite"] = round(sum(len(other[(ds, n)]) for n in names) / len(names), 2)
        row["entries_per_name_flash38"] = round(sum(len(main[(ds, n)]) for n in names) / len(names), 2)
        types.append(row)
        print("  ".join(f"{k} {v}" for k, v in row.items()))
    write_csv(OUT / "agreement_types.csv", types)


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("dict").add_argument("--data-dir", required=True)
    sub.add_parser("map").add_argument("--mapper", choices=list(MAPPERS), required=True)
    sub.add_parser("score")
    sub.add_parser("agree")
    a = ap.parse_args()
    {"dict": cmd_dict, "map": cmd_map, "score": cmd_score, "agree": cmd_agree}[a.cmd](a)


if __name__ == "__main__":
    main()

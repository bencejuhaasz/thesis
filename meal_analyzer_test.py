import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

import benchmark as B
import meal_analyzer as M

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
RUNS = {"final_n5k_lite_macros": ("nutrition5k", "P3_macros"),
        "final_n5k_lite_recipe": ("nutrition5k", "P3_recipe"),
        "final_snapme_lite_hint": ("snapme", "P3_macros")}


def manifest(run):
    return json.loads(sorted((RESULTS / run).glob("manifest_*.json"))[0].read_text())


def records(run):
    last = {}
    for line in (RESULTS / run / "results.jsonl").open():
        r = json.loads(line)
        last[str(r["sample_id"])] = r
    return last


def check_settings(run, base):
    man = manifest(run)
    ds = next(iter(man["datasets"].values()))
    m = man["models"][0]
    return {"prompt": ds["prompt"] == M.PROMPTS[base], "schema": ds["schema"] == M.SCHEMA,
            "model": m["model"] == M.MODEL, "temperature": m["temperature"] == M.TEMPERATURE,
            "price": m["price"] == M.PRICE, "max_image_side": man["max_image_side"] == M.MAX_IMAGE_SIDE}


def check_inputs(run, name, base):
    man = manifest(run)
    ds = man["datasets"][name]
    cfg = {**B.DATASETS[name], "select": ds["select"], "use_text": ds["use_text"],
           "prompt": ds["prompt_variant"]}
    df = B.load_dataset(name, cfg)
    df = df[df["sample_id"].astype(str).isin([str(s) for s in ds["sample_ids"]])]
    recs = records(run)
    n = same_image = same_size = same_prompt = 0
    for _, row in df.iterrows():
        sid = str(row["sample_id"])
        if sid not in recs:
            continue
        n += 1
        data, _, size = B.prepare_image(row["image_path"])
        m_data, m_size = M.prepare_image(Path(row["image_path"]))
        same_image += data == m_data
        same_size += m_size == recs[sid]["image_size"]
        prompt, _ = B.build_prompt(row, cfg["use_text"], cfg["prompt"])
        text = row["text"].strip() if cfg["use_text"] else None
        same_prompt += prompt == M.build_canonical_prompt(M.PROMPTS[base], text)
    return n, same_image, same_size, same_prompt


def check_parse():
    ok = same = failed = failed_too = 0
    for run in sorted(p.name for p in RESULTS.glob("final_*lite*")):
        for r in records(run).values():
            if r["parse_ok"]:
                ok += 1
                _, items, total = M.parse(r["text"])
                p = r["pred"]
                same += (len(items) == p["n_items"]
                         and all(np.isclose(total[k], p[k], atol=0.051) for k in M.FIELDS))
            else:
                failed += 1
                try:
                    M.parse(r["text"])
                except Exception:
                    failed_too += 1
    return ok, same, failed, failed_too


def check_errors():
    bad = {"not JSON": "no json here",
           "no items": '{"general_description": "x"}',
           "negative value": json.dumps({"items": [{"name": "x", "estimated_calories": -1,
                                                    "estimated_weight_grams": 10,
                                                    "estimated_carbohydrate_grams": 1,
                                                    "estimated_protein_grams": 1,
                                                    "estimated_fat_grams": 1}]})}
    out = {}
    for label, text in bad.items():
        try:
            M.parse(text)
            out[label] = False
        except Exception:
            out[label] = True
    p = subprocess.run([sys.executable, str(HERE / "meal_analyzer.py"), str(HERE / "missing.jpg")],
                       capture_output=True, text=True)
    out["missing image"] = p.returncode == 1 and "error" in json.loads(p.stdout)
    return out


ap = argparse.ArgumentParser()
ap.add_argument("--data-dir", required=True)
B.DATA_DIR = Path(ap.parse_args().data_dir)

for run, (name, base) in RUNS.items():
    s = check_settings(run, base)
    print(f"{run}: settings equal to the manifest: {sum(s.values())}/{len(s)} {s}")
    n, image, size, prompt = check_inputs(run, name, base)
    print(f"  meals {n}: same JPEG bytes {image}/{n}, same image size as recorded {size}/{n}, "
          f"same prompt {prompt}/{n}")
ok, same, failed, failed_too = check_parse()
print(f"Flash-Lite decision runs: parsed responses with the same items and totals {same}/{ok}, "
      f"rejected responses also rejected {failed_too}/{failed}")
e = check_errors()
print(f"error cases handled: {sum(e.values())}/{len(e)} {e}")

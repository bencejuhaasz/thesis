from __future__ import annotations

import os
import re
from pathlib import Path

import pandas as pd

IMG_EXT = {".jpg", ".jpeg", ".png", ".heic", ".webp"}
ITEM_RX = re.compile(r"^food_item_(\d+)_(.+)$")

MEAL_RENAME = {
    "food_item_count": "n_items_declared",
    "total_kcal": "kcal", "total_protein_g": "protein_g",
    "total_carbs_g": "carb_g", "total_fat_g": "fat_g",
    "total_portion_g": "served_g", "total_consumed_g": "consumed_g",
}
ITEM_RENAME = {"before_portion_g": "served_g", "after_portion_g": "leftover_g",
               "energy_kcal": "kcal", "carbs_g": "carb_g"}
ITEM_FIELDS = ["name", "served_g", "leftover_g", "consumed_g",
               "kcal", "protein_g", "carb_g", "fat_g"]
NUTR = ["kcal", "protein_g", "carb_g", "fat_g"]


def _index_images(img_root: Path) -> dict[str, list[Path]]:
    idx: dict[str, list[Path]] = {}
    for dirpath, _, files in os.walk(img_root):
        for f in files:
            if os.path.splitext(f)[1].lower() in IMG_EXT:
                idx.setdefault(f, []).append(Path(dirpath) / f)
    return idx


def _resolve(fp, fn, bases: list[Path], idx) -> Path | None:
    if isinstance(fp, str) and fp.strip():
        p = Path(fp.strip())
        for cand in ([p] if p.is_absolute() else [b / p for b in bases]):
            if cand.is_file():
                return cand
        fn = fn if isinstance(fn, str) and fn.strip() else p.name
    if isinstance(fn, str) and fn.strip():
        hits = idx.get(Path(fn.strip()).name, [])
        if len(hits) == 1:
            return hits[0]
    return None


def _items_long(df: pd.DataFrame) -> pd.DataFrame:
    cols = [(c, int(m.group(1)), m.group(2)) for c in df.columns
            if (m := ITEM_RX.match(c))]
    parts = []
    for n in sorted({n for _, n, _ in cols}):
        part = pd.DataFrame({f: df[c].to_numpy() for c, k, f in cols if k == n})
        part.insert(0, "item_no", n)
        part.insert(0, "meal_idx", df.index.to_numpy())
        parts.append(part)
    items = pd.concat(parts, ignore_index=True).rename(columns=ITEM_RENAME)
    num = [f for f in ITEM_FIELDS if f != "name"]
    items[num] = items[num].apply(pd.to_numeric, errors="coerce")
    empty = items["name"].isna() & items[num].isna().all(axis=1)
    return items[~empty].sort_values(["meal_idx", "item_no"], ignore_index=True)


def load_acetada(root: str | Path = "."):
    root = Path(root)
    csv = root / "ACETADA-HF-dataset.csv"
    raw = pd.read_csv(csv)
    items = _items_long(raw)

    meal_cols = [c for c in raw.columns if not ITEM_RX.match(c)]
    meals = raw[meal_cols].rename(columns=MEAL_RENAME).copy()

    img_root = root / "ACETADA"
    idx = _index_images(img_root)
    bases = [csv.parent, root, img_root]
    meals["before_path"] = [_resolve(a, b, bases, idx)
                            for a, b in zip(meals["before_filepath"], meals["before_filename"])]
    meals["has_before"] = meals["before_path"].notna()
    meals["n_items"] = items.groupby("meal_idx").size().reindex(meals.index, fill_value=0).to_numpy()
    meals["suspect"] = (
        (meals["served_g"] <= 0) | (meals["consumed_g"] < 0)
        | (meals["consumed_g"] > meals["served_g"] + 1)
        | (meals[NUTR] < 0).any(axis=1)
        | (meals["n_items"] != meals["n_items_declared"])
    )
    return meals, items

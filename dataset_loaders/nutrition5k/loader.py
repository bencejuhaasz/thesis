from __future__ import annotations

import csv
from pathlib import Path

import pandas as pd

DISH_COLS = ["dish_id", "total_calories", "total_mass",
             "total_fat", "total_carb", "total_protein"]
INGR_COLS = ["ingr_id", "ingr_name", "grams",
             "calories", "fat", "carb", "protein"]
N_I = len(INGR_COLS)


def _read_dish_csv(path: Path):
    dishes, ingrs = [], []
    with path.open(newline="") as f:
        for row in csv.reader(f):
            while row and row[-1].strip() == "":
                row = row[:-1]
            if not row:
                continue
            rest = row[6:] if (len(row) - 6) % N_I == 0 else row[7:]
            dishes.append(row[:6])
            ingrs += [[row[0]] + rest[i:i + N_I] for i in range(0, len(rest), N_I)]
    return dishes, ingrs


def load_nutrition5k(root: str | Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    root = Path(root)
    all_d, all_i = [], []
    for cafe in ("cafe1", "cafe2"):
        p = root / "metadata" / f"dish_metadata_{cafe}.csv"
        if p.exists():
            d, i = _read_dish_csv(p)
            all_d += d
            all_i += i

    dishes = pd.DataFrame(all_d, columns=DISH_COLS)
    dishes[DISH_COLS[1:]] = dishes[DISH_COLS[1:]].astype(float)
    ingredients = pd.DataFrame(all_i, columns=["dish_id"] + INGR_COLS)
    ingredients[INGR_COLS[2:]] = ingredients[INGR_COLS[2:]].astype(float)

    overhead = root / "imagery" / "realsense_overhead"
    dishes["rgb_path"] = [overhead / d / "rgb.png" for d in dishes["dish_id"]]
    dishes["has_overhead"] = [p.exists() for p in dishes["rgb_path"]]
    return dishes.set_index("dish_id", drop=False), ingredients

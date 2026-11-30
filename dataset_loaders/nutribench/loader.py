from __future__ import annotations

from pathlib import Path

import pandas as pd

RENAME = {"carb": "carb_g", "protein": "protein_g", "fat": "fat_g", "energy": "kcal"}
NUM = list(RENAME.values())
READERS = {".parquet": pd.read_parquet, ".csv": pd.read_csv,
           ".jsonl": lambda p: pd.read_json(p, lines=True), ".json": pd.read_json}


def load_nutribench(root: str | Path) -> pd.DataFrame:
    files = sorted(p for p in (Path(root) / "v2").glob("*") if p.suffix in READERS)
    df = pd.concat([READERS[p.suffix](p) for p in files], ignore_index=True)
    df = df.rename(columns=RENAME)
    df[NUM] = df[NUM].astype(float)
    return df[["meal_description", *NUM, "serving_type"]]

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

COLS = ["sample", "mass_g", "energy", "protein_g", "fat_g", "carb_g"]
KJ_PER_KCAL = 4.184
IMG_EXT = {".jpg", ".jpeg", ".png"}
MAIN_VIEW = "camera_4.jpg"


def _read_split(path: Path, split: str) -> pd.DataFrame:
    rows = [line.split() for line in path.read_text(encoding="utf-8").splitlines() if line.split()]
    df = pd.DataFrame(rows, columns=COLS)
    df[COLS[1:]] = df[COLS[1:]].astype(float)
    df["split"] = split
    return df


def _view_key(p: Path) -> tuple[int, str]:
    m = re.search(r"(\d+)", p.stem)
    return (int(m.group(1)) if m else 1_000, p.name)


def _find_data_dir(root: Path, samples: pd.Series) -> Path:
    probe = samples.head(50).tolist()
    cands = [root] + sorted(p for p in root.iterdir() if p.is_dir())
    return max(cands, key=lambda c: sum((c / s).is_dir() for s in probe))


def _views(d: Path) -> list[Path]:
    if not d.is_dir():
        return []
    return sorted((p for p in d.iterdir() if p.suffix.lower() in IMG_EXT
                   and not p.stem.startswith(("rgb-d", "depth"))), key=_view_key)


def load_omnifood8k(root: str | Path) -> pd.DataFrame:
    root = Path(root)
    splits = {s: hits[0] for s in ("train", "test", "val")
              if (hits := sorted(root.glob(f"*{s}*.txt")))}
    df = pd.concat([_read_split(p, s) for s, p in splits.items()], ignore_index=True)

    atwater = (4 * df["protein_g"] + 4 * df["carb_g"] + 9 * df["fat_g"]) / df["energy"].where(df["energy"] > 0)
    in_kj = 0.8 < atwater.median() * KJ_PER_KCAL < 1.25
    df["kcal"] = df["energy"] / (KJ_PER_KCAL if in_kj else 1.0)

    base = _find_data_dir(root, df["sample"])
    sample_dirs = [base / s for s in df["sample"]]
    df["views"] = [_views(d) for d in sample_dirs]
    df["image_path"] = [d / MAIN_VIEW if d / MAIN_VIEW in v else (v[0] if v else None)
                        for d, v in zip(sample_dirs, df["views"])]
    df["has_image"] = df["image_path"].notna()
    return df.set_index("sample", drop=False)

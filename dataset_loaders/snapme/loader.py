from __future__ import annotations

import os
from pathlib import Path

import pandas as pd

NUTRIENTS = {"KCAL": "kcal", "CARB": "carb_g", "PROT": "protein_g", "TFAT": "fat_g",
             "FoodAmt": "mass_g"}
IMG_EXT = {".jpeg", ".jpg", ".png"}
ROLE_DIRS = {"before": "before_photos", "front": "front_photos"}


def _find_linkfile(root: Path) -> Path:
    hits = sorted(p for p in root.rglob("*.csv") if "linkfile" in p.name.lower())
    master = [p for p in hits if "master" in p.name.lower()]
    return (master or hits)[0]


def _index_images(root: Path) -> dict[str, list[Path]]:
    idx: dict[str, list[Path]] = {}
    for dirpath, _, files in os.walk(root):
        for f in files:
            if os.path.splitext(f)[1].lower() in IMG_EXT:
                idx.setdefault(f, []).append(Path(dirpath) / f)
    return {f: sorted(ps) for f, ps in idx.items()}


def _pick(name: str, roles: list[str], idx: dict[str, list[Path]]) -> Path | None:
    ps = idx.get(name, [])
    if len(ps) <= 1:
        return ps[0] if ps else None
    for r in roles:
        hit = [p for p in ps if p.parent.name == ROLE_DIRS[r]]
        if len(hit) == 1:
            return hit[0]
    return None


def load_snapme(root: str | Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    root = Path(root)
    items = pd.read_csv(_find_linkfile(root), low_memory=False)
    items["has_image"] = items["filename"].notna()

    it = items[items["has_image"]]
    g = it.groupby("filename")
    images = g.agg(packaged=("packaged_food", "max")).join(
        g[list(NUTRIENTS)].sum().rename(columns=NUTRIENTS))
    images = images.join(g.apply(
        lambda d: "; ".join(f"{f} ({a:.0f} g)" for f, a in zip(d["Food_Description"], d["FoodAmt"])),
        include_groups=False).rename("description"))
    images["packaged"] = images["packaged"].fillna(0).astype(bool)

    idx = _index_images(root)
    images["path"] = [_pick(f, ["front", "before"] if p else ["before", "front"], idx)
                      for f, p in zip(images.index, images["packaged"])]
    images["has_file"] = images["path"].notna()
    images.index.name = "filename"
    return items, images

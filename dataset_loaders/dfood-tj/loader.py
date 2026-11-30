from __future__ import annotations

import os
import re
from pathlib import Path

import pandas as pd

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
NUTR = ["carb_g", "fat_g", "protein_g", "fiber_g", "kcal"]

KEYS = {
    "image_id":  ("image", "img", "picture", "pic", "photo", "图片", "图像", "照片"),
    "food_id":   ("food_id", "foodid", "food", "食物编号", "食物id", "食物"),
    "carb_g":    ("carb", "碳水"),
    "fat_g":     ("fat", "脂肪"),
    "protein_g": ("protein", "蛋白"),
    "fiber_g":   ("fiber", "fibre", "纤维"),
    "kcal":      ("calor", "energy", "kcal", "热量", "能量", "卡路里"),
    "patient_id": ("patient", "患者", "病人"),
    "date":       ("date", "time", "日期", "时间"),
    "weight_g":   ("weight", "mass", "gram", "重量", "克"),
    "food_name":  ("name", "名称", "菜名", "食物名"),
}
ORDER = ["carb_g", "fat_g", "protein_g", "fiber_g", "kcal", "patient_id",
         "date", "weight_g", "food_name", "image_id", "food_id"]


def _norm(s) -> str:
    return re.sub(r"[\s\-\.()\[\]/（）]+", "_", str(s)).strip("_").lower()


def _match(df: pd.DataFrame, targets: list[str]) -> dict[str, str]:
    cm, used = {}, set()
    for tgt in [t for t in ORDER if t in targets]:
        cands = [c for c in df.columns if c not in used
                 and any(k in _norm(c) for k in KEYS[tgt])]
        if tgt in NUTR + ["weight_g"]:
            cands = [c for c in cands
                     if pd.to_numeric(df[c], errors="coerce").notna().mean() > 0.5]
        if len(cands) == 1:
            cm[tgt] = cands[0]
            used.add(cands[0])
    return cm


def _find(root: Path, pattern: str) -> Path | None:
    hits = sorted(root.rglob(pattern))
    return hits[0] if hits else None


def _id_key(v) -> str | None:
    if pd.isna(v):
        return None
    s = Path(str(v).strip()).stem
    if re.fullmatch(r"\d+(\.0+)?", s):
        return str(int(float(s)))
    return s.lower()


def _index_images(d: Path) -> dict[str, Path]:
    idx: dict[str, Path] = {}
    for dirpath, _, files in os.walk(d):
        for f in files:
            if os.path.splitext(f)[1].lower() in IMG_EXT:
                idx.setdefault(_id_key(f), Path(dirpath) / f)
    return idx


def _food_ids(v) -> list[int]:
    return sorted(int(x) for x in re.findall(r"\d+", str(v)))


def _add_mass(images: pd.DataFrame, raw: pd.DataFrame) -> pd.DataFrame:
    r = raw.copy()
    r["_key"] = r["image_id"].ffill().map(_id_key)
    for c in ("weight_g", "kcal"):
        r[c] = pd.to_numeric(r[c], errors="coerce")
    agg = r.groupby("_key").agg(
        mass_g=("weight_g", "sum"),
        _kcal_items=("kcal", "sum"),
        food_names=("food_name", lambda s: "; ".join(map(str, s))),
        _ids_items=("food_id", lambda s: sorted(int(float(x)) for x in s)),
    )
    images = images.copy()
    images["_key"] = images["image_id"].map(_id_key)
    images = images.merge(agg, left_on="_key", right_index=True, how="left")
    kcal_ok = (images["_kcal_items"] - images["kcal"]).abs() <= \
        (0.05 + 0.001 * images["kcal"].abs())
    ids_ok = [isinstance(b, list) and _food_ids(a) == b
              for a, b in zip(images["food_id"], images["_ids_items"])]
    mass_ok = kcal_ok & pd.Series(ids_ok, index=images.index)
    images.loc[~mass_ok, "mass_g"] = float("nan")
    return images.drop(columns=["_key", "_kcal_items", "_ids_items"])


def load_fnutr(root: str | Path):
    root = Path(root)
    truth = _find(root, "truth.xls") or _find(root, "truth.xlsx")
    base = truth.parent.parent
    images = pd.read_excel(truth)
    cm = _match(images, ["image_id", "food_id", *NUTR])
    images = images.rename(columns={v: k for k, v in cm.items()})
    images[NUTR] = images[NUTR].apply(pd.to_numeric, errors="coerce")

    idx = _index_images(base / "img")
    images["path"] = [idx.get(_id_key(v)) for v in images["image_id"]]
    images["has_file"] = images["path"].notna()

    raw = pd.read_excel(_find(base, "truth_raw.xlsx"))
    rcm = _match(raw, ["image_id", "food_id", "patient_id", "date",
                       "weight_g", "food_name", *NUTR])
    raw = raw.rename(columns={v: k for k, v in rcm.items()})
    return _add_mass(images, raw), raw

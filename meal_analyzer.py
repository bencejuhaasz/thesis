#!/usr/bin/env python3
import argparse
import io
import json
import re
import sys
import time
from pathlib import Path

MODEL = "gemini-3.5-flash-lite"
TEMPERATURE = 0.1
PRICE = {"in": 0.30, "out": 2.50}
MAX_IMAGE_SIDE = 1024
JPEG_QUALITY = 90
MAX_RETRIES = 3
TOL = 0.5
MIN_KCAL = 20.0

CANONICAL_JSON_SCHEMA_EXAMPLE = """{
  "general_description": "Brief description of the meal",
  "items": [
    {
      "name": "ingredient name",
      "estimated_calories": 123,
      "estimated_weight_grams": 45
    }
  ]
}"""

PROMPT_P3_ANTI_SNAP = """You are a clinical nutrition assistant. Analyze this meal photo.

CRITICAL INSTRUCTIONS:
1. Estimate the ACTUAL PORTION SIZE visible in the photo - NOT a standard serving
2. Do NOT snap to typical/reference portions
3. Use standard servings ONLY as a sanity-check bound if your estimate is wildly implausible
4. If the photo shows a smaller or larger amount than typical, estimate what you SEE

For each visible food item, estimate:
- Weight in grams (the actual visible amount)
- Calories (based on the actual visible portion)

Return ONLY valid JSON (no markdown, no extra text) matching this structure:
""" + CANONICAL_JSON_SCHEMA_EXAMPLE


def build_canonical_prompt(base, user_hint=None):
    if user_hint:
        return f"User hint: {user_hint}\n\n{base}\n\nAnalyze the image:"
    return base + "\n\nAnalyze the image:"


MACROS_JSON_SCHEMA_EXAMPLE = """{
  "general_description": "Brief description of the meal",
  "items": [
    {
      "name": "ingredient name",
      "estimated_calories": 123,
      "estimated_weight_grams": 45,
      "estimated_carbohydrate_grams": 12,
      "estimated_protein_grams": 8,
      "estimated_fat_grams": 5
    }
  ]
}"""


def _replace_once(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f"prompt template changed: {old[:40]!r} not found exactly once")
    return text.replace(old, new)


PROMPT_P3_MACROS = _replace_once(_replace_once(
    PROMPT_P3_ANTI_SNAP,
    "- Calories (based on the actual visible portion)\n",
    "- Calories (based on the actual visible portion)\n"
    "- Carbohydrate, protein and fat in grams (for the actual visible portion)\n"),
    CANONICAL_JSON_SCHEMA_EXAMPLE, MACROS_JSON_SCHEMA_EXAMPLE)

_MACROS_ITEM_BLOCK = (
    "For each visible food item, estimate:\n"
    "- Weight in grams (the actual visible amount)\n"
    "- Calories (based on the actual visible portion)\n"
    "- Carbohydrate, protein and fat in grams (for the actual visible portion)\n")
_DESC_EXAMPLE = '"general_description": "Brief description of the meal"'
_CARB_DEF = "Carbohydrate = total carbohydrate (starch, sugars and fiber).\n"

PROMPT_P3_RECIPE = _replace_once(_replace_once(
    PROMPT_P3_MACROS, _MACROS_ITEM_BLOCK,
    "WORK IN THIS ORDER:\n"
    "1. In \"general_description\", name each dish by its usual name and cuisine, and say how "
    "it is normally prepared (for example \"stir-fried in oil\", \"deep-fried in batter\", "
    "\"braised in a sweet soy sauce\", \"dressed with mayonnaise\"). Note the fat and sugar this "
    "preparation normally adds, even if you cannot see it in the photo.\n"
    "2. Then list the food items. Use the photo to decide WHAT is on the plate and HOW MUCH of "
    "each item there is. Use your knowledge of how the dish is normally made to decide what it "
    "CONTAINS per gram.\n"
    "3. Cooking oil, butter, sauce, dressing or sugar that the preparation normally includes "
    "belongs to the food it was cooked with: count it in that item's calories, carbohydrate and "
    "fat. List it as a separate item only if it is served separately (a dip, a dressing on the "
    "side, a pool of oil or sauce). Do not add ingredients the dish does not normally contain.\n"
    "\n"
    "For each food item, estimate:\n"
    "- Weight in grams (the actual amount in the photo, as served)\n"
    "- Calories (for that amount, as prepared)\n"
    "- Carbohydrate, protein and fat in grams (for that amount, as prepared)\n" + _CARB_DEF),
    _DESC_EXAMPLE,
    '"general_description": "Dishes, cuisine and how they are normally prepared, '
    'with the fat and sugar this adds"')

PROMPTS = {"P3_macros": PROMPT_P3_MACROS, "P3_recipe": PROMPT_P3_RECIPE}

FIELDS = {"kcal": "estimated_calories", "mass_g": "estimated_weight_grams",
          "carb_g": "estimated_carbohydrate_grams", "protein_g": "estimated_protein_grams",
          "fat_g": "estimated_fat_grams"}

SCHEMA = {
    "type": "object",
    "properties": {
        "general_description": {"type": "string"},
        "items": {"type": "array", "items": {
            "type": "object",
            "properties": {"name": {"type": "string"},
                           **{f: {"type": "number"} for f in FIELDS.values()}},
            "required": ["name", *FIELDS.values()],
            "additionalProperties": False}},
    },
    "required": ["general_description", "items"],
    "additionalProperties": False,
}


def prepare_image(path):
    from PIL import Image, ImageOps
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        im.thumbnail((MAX_IMAGE_SIDE, MAX_IMAGE_SIDE))
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=JPEG_QUALITY)
        return buf.getvalue(), list(im.size)


def call_gemini(prompt, image):
    from google import genai
    from google.genai import types
    client = genai.Client()
    config = types.GenerateContentConfig(response_mime_type="application/json",
                                         response_json_schema=SCHEMA, temperature=TEMPERATURE)
    parts = [types.Part.from_bytes(data=image, mime_type="image/jpeg"), prompt]
    err = None
    for attempt in range(MAX_RETRIES + 1):
        t0 = time.perf_counter()
        try:
            r = client.models.generate_content(model=MODEL, contents=parts, config=config)
            u = r.usage_metadata
            usage = {"in": getattr(u, "prompt_token_count", None),
                     "out": getattr(u, "candidates_token_count", None),
                     "reasoning": getattr(u, "thoughts_token_count", None)}
            return r.text, usage, round(time.perf_counter() - t0, 3), attempt
        except Exception as e:
            err = f"{type(e).__name__}: {e}"
            if attempt < MAX_RETRIES:
                time.sleep(min(60, 2 ** attempt * 5))
    raise RuntimeError(err)


def cost_of(usage):
    if not usage or usage.get("in") is None:
        return None
    out = (usage.get("out") or 0) + (usage.get("reasoning") or 0)
    return round(usage["in"] / 1e6 * PRICE["in"] + out / 1e6 * PRICE["out"], 6)


def flags_of(item):
    w, kc, c, p, f = (item[k] for k in ("mass_g", "kcal", "carb_g", "protein_g", "fat_g"))
    flags = []
    if c + p + f > w:
        flags.append("mass_rule")
    if kc >= MIN_KCAL and abs(4 * c + 4 * p + 9 * f - kc) > TOL * kc:
        flags.append("energy_rule")
    return flags


def extract_json(text):
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    clean = text.strip()
    if "```json" in clean:
        clean = clean.split("```json")[1].split("```")[0]
    elif "```" in clean:
        clean = clean.split("```")[1].split("```")[0]
    try:
        return json.loads(clean)
    except json.JSONDecodeError:
        pass
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if m:
        return json.loads(m.group(0))
    raise json.JSONDecodeError("no JSON object found", text, 0)


def parse(text):
    if text is None:
        raise ValueError("no text in the response")
    obj = extract_json(text)
    items = obj.get("items")
    if not isinstance(items, list):
        raise ValueError("no 'items' list")
    out = []
    for i, it in enumerate(items):
        row = {"name": it.get("name")}
        for k, f in FIELDS.items():
            v = it.get(f)
            if not isinstance(v, (int, float)) or isinstance(v, bool) or v < 0:
                raise ValueError(f"bad items[{i}].{f}: {v!r}")
            row[k] = float(v)
        row["flags"] = flags_of(row)
        out.append(row)
    total = {k: round(sum(r[k] for r in out), 1) for k in FIELDS}
    return obj.get("general_description"), out, total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("--hint")
    ap.add_argument("--prompt", choices=sorted(PROMPTS), default="P3_macros")
    args = ap.parse_args()

    result = {"model": MODEL, "prompt": args.prompt, "image": args.image}
    try:
        data, size = prepare_image(Path(args.image))
        result["image_size"] = size
        prompt = build_canonical_prompt(PROMPTS[args.prompt], args.hint)
        text, usage, latency, retries = call_gemini(prompt, data)
        result.update(latency_s=latency, retries=retries, usage=usage, cost_usd=cost_of(usage))
        description, items, total = parse(text)
        result.update(description=description, items=items, total=total,
                      flagged_items=sum(bool(r["flags"]) for r in items))
    except Exception as e:
        result["error"] = f"{type(e).__name__}: {e}"
        print(json.dumps(result, ensure_ascii=False, indent=2))
        sys.exit(1)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

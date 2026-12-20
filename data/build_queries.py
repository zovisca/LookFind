#!/usr/bin/env python
"""Build a referring-expression test set from Fashionpedia annotations (no manual labeling needed).

For each garment instance we write descriptions from its category and fine-grained attributes, at four
difficulty levels, and keep a description ONLY if it matches exactly one garment in the image. That way every
query has one correct box (the ground truth).

  L1_category     "the skirt"                       category is unique in the image
  L2_one_attr     "the mini skirt"                  category + 1 attribute
  L3_two_attr     "the mini pleated skirt"          category + 2 attributes
  L4_disambig     "the mini skirt"                  image has 2+ skirts; one attribute tells this one apart
  L0_absent       "the skirt"                       no skirt in the image: the right answer is "not found"

Usage (see notebooks/LookFind_Colab.ipynb):
    python data/build_queries.py \
        --ann  fashionpedia/instances_attributes_val2020.json \
        --images-dir fashionpedia/test \
        --out  data/queries_val.jsonl --per-level 300 --seed 0

The protocol (filters, attribute groups, cleaning rules) is documented in docs/DATASET.md.
"""

from __future__ import annotations

import argparse
import itertools
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

# Fashionpedia category supercategories that are whole garments (not sleeves, zippers, pockets...).
GARMENT_SUPERCATEGORIES = {"upperbody", "lowerbody", "wholebody", "legs and feet", "head", "neck", "arms and hands",
                           "waist", "others"}
# Attribute supercategories that people actually use when describing clothes. Matched as substrings.
ATTRIBUTE_GROUPS = ("length", "silhouette", "textile pattern", "waistline", "opening type", "nickname")
# Attribute values that do not help describe an item.
SKIP_ATTRIBUTE_PREFIXES = ("no ", "no-", "normal", "symmetrical", "regular (fit)", "plain")
# Nicer names for Fashionpedia categories (the rest use the first name before a comma).
CATEGORY_NAMES = {
    "top, t-shirt, sweatshirt": "top",
    "shirt, blouse": "shirt",
    "bag, wallet": "bag",
    "glasses": "glasses",
    "headband, head covering, hair accessory": "headband",
    "tights, stockings": "tights",
    "leg warmer": "leg warmer",
}
MIN_AREA_FRACTION = 0.01  # skip garments smaller than 1% of the image (too small to judge)
# L0_absent: garment types asked about when absent, each with the categories that would make the question unfair.
ABSENT_FAMILIES = {
    "skirt": {"skirt"},
    "pants": {"pants", "tights"},
    "shorts": {"shorts"},
    "dress": {"dress", "jumpsuit"},
    "jacket": {"jacket", "coat", "cape", "vest", "cardigan"},
    "coat": {"jacket", "coat", "cape", "vest", "cardigan"},
    "hat": {"hat", "headband"},
    "bag": {"bag"},
    "glasses": {"glasses"},
}


def clean_category(name: str) -> str:
    return CATEGORY_NAMES.get(name, name.split(",")[0].strip())


def clean_attribute(name: str) -> str | None:
    n = re.sub(r"\s*\(.*?\)\s*", " ", name).strip().lower()  # "mini (length)" -> "mini"
    if not n or any(name.lower().startswith(p) for p in SKIP_ATTRIBUTE_PREFIXES):
        return None
    return n


def phrase(category: str, attrs: tuple[str, ...]) -> str:
    return " ".join(("the", *attrs, category))


def matches(inst: dict, category: str, attrs: tuple[str, ...]) -> bool:
    return inst["category"] == category and set(attrs) <= inst["attrs"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ann", required=True, help="Fashionpedia instances_attributes_*.json")
    ap.add_argument("--images-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--per-level", type=int, default=300, help="max queries per difficulty level")
    ap.add_argument("--max-per-image", type=int, default=1, help="max queries per image per level")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    data = json.loads(Path(a.ann).read_text())
    cats = {c["id"]: c for c in data["categories"]}
    attr_info = {x["id"]: x for x in data.get("attributes", [])}
    print("Category supercategories found:", sorted({c.get("supercategory", "") for c in cats.values()}))
    print("Attribute supercategories found:", sorted({x.get("supercategory", "") for x in attr_info.values()}))

    usable_attr = {}
    for aid, x in attr_info.items():
        if any(g in x.get("supercategory", "").lower() for g in ATTRIBUTE_GROUPS):
            cleaned = clean_attribute(x["name"])
            if cleaned:
                usable_attr[aid] = cleaned

    images = {im["id"]: im for im in data["images"]}
    images_dir = Path(a.images_dir)
    per_image: dict[int, list[dict]] = defaultdict(list)
    for ann in data["annotations"]:
        cat = cats.get(ann["category_id"])
        im = images.get(ann["image_id"])
        if not cat or not im or ann.get("iscrowd", 0):
            continue
        if cat.get("supercategory", "").lower() not in GARMENT_SUPERCATEGORIES:
            continue
        per_image[ann["image_id"]].append({
            "ann_id": ann["id"],
            "category": clean_category(cat["name"]),
            "attrs": {usable_attr[i] for i in ann.get("attribute_ids", []) if i in usable_attr},
            "bbox": ann["bbox"],
            "area_frac": ann["bbox"][2] * ann["bbox"][3] / (im["width"] * im["height"]),
        })

    rng = random.Random(a.seed)
    pools: dict[str, list[dict]] = defaultdict(list)
    missing = 0
    for image_id, insts in per_image.items():
        im = images[image_id]
        if not (images_dir / im["file_name"]).exists():
            missing += 1
            continue
        found: dict[str, list[dict]] = defaultdict(list)
        cat_count = Counter(i["category"] for i in insts)
        for target in insts:
            if target["area_frac"] < MIN_AREA_FRACTION:
                continue
            others = [o for o in insts if o is not target]
            attrs = sorted(target["attrs"])

            def unique(at: tuple[str, ...]) -> bool:
                return not any(matches(o, target["category"], at) for o in others)

            options = []
            if cat_count[target["category"]] == 1:
                options.append(("L1_category", ()))
                options += [("L2_one_attr", (x,)) for x in attrs]
                options += [("L3_two_attr", pair) for pair in itertools.combinations(attrs, 2)]
            else:
                options += [("L4_disambig", (x,)) for x in attrs if unique((x,))]
            for level, at in options:
                if level != "L4_disambig" and not unique(at):
                    continue
                x, y, w, h = target["bbox"]
                found[level].append({
                    "image_id": image_id,
                    "file_name": im["file_name"],
                    "width": im["width"],
                    "height": im["height"],
                    "ann_id": target["ann_id"],
                    "category": target["category"],
                    "attributes": list(at),
                    "query": phrase(target["category"], at),
                    "level": level,
                    "gt_box": [x, y, x + w, y + h],
                    "same_category_in_image": cat_count[target["category"]],
                })
        for level, items in found.items():
            rng.shuffle(items)
            pools[level].extend(items[: a.max_per_image])

    out = []
    for level in ("L1_category", "L2_one_attr", "L3_two_attr", "L4_disambig"):
        items = pools.get(level, [])
        rng.shuffle(items)
        out.extend(items[: a.per_level])
        print(f"{level:12s} available={len(items):5d} kept={min(len(items), a.per_level)}")
    # L0_absent: a garment type that is NOT in the photo; the right answer is "not found". Built with its own
    # random generator after the other levels, so L1-L4 stay exactly as before. A type is only asked when no
    # garment of the same family is present (no "the coat" next to a jacket).
    rng0 = random.Random(a.seed + 1)
    absent = []
    for image_id, insts in per_image.items():
        im = images[image_id]
        if not (images_dir / im["file_name"]).exists():
            continue
        present = {i["category"] for i in insts}
        options = [cat for cat, family in ABSENT_FAMILIES.items() if not (present & family)]
        if options:
            cat = rng0.choice(sorted(options))
            absent.append({
                "image_id": image_id, "file_name": im["file_name"], "width": im["width"], "height": im["height"],
                "ann_id": None, "category": cat, "attributes": [], "query": f"the {cat}",
                "level": "L0_absent", "gt_box": None, "same_category_in_image": 0,
            })
    rng0.shuffle(absent)
    out.extend(absent[: a.per_level])
    print(f"{'L0_absent':12s} available={len(absent):5d} kept={min(len(absent), a.per_level)}")

    for i, rec in enumerate(out):
        rec["id"] = i

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w") as f:
        for rec in out:
            f.write(json.dumps(rec) + "\n")
    print(f"Wrote {len(out)} queries to {a.out}. Images listed but not found on disk: {missing}")


if __name__ == "__main__":
    main()

# Dataset protocol

## Source

**Fashionpedia** (Jia et al., ECCV 2020), validation split: `instances_attributes_val2020.json` and the images in
`val_test2020.zip`. Each garment has a bounding box, a category and fine-grained attributes. The validation split is
used as the test set because the official test split has no public labels. Annotations are CC BY 4.0.

Why a public dataset: it already has boxes **and** attributes per garment, so referring expressions with a known
correct box can be generated automatically and reproducibly, without manual annotation.

## From annotations to queries (`data/build_queries.py`)

1. **Garments only.** Keep categories whose supercategory is a whole garment or accessory (upper body, lower body,
   whole body, legs and feet, head, neck, arms and hands, waist, others). Garment parts (sleeve, neckline, pocket),
   closures and decorations are dropped.
2. **Size filter.** Skip garments smaller than 1% of the image area, and crowd annotations.
3. **Attributes people use.** Keep attributes from the groups length, silhouette, textile pattern, waistline,
   opening type and nickname. Values that do not describe anything are dropped (`no ...`, `normal ...`,
   `symmetrical`, `regular (fit)`, `plain`). Parentheses are removed: `mini (length)` → `mini`.
4. **Category names.** First name before a comma (`shirt, blouse` → `shirt`), with a few overrides in
   `CATEGORY_NAMES`.
5. **Expressions.** `"the" + attributes + category`, e.g. `the mini pleat skirt`.
6. **Uniqueness.** A query is kept only if **exactly one** garment in the image matches its category and all its
   attributes. Every query therefore has one correct box.
7. **Difficulty levels.**

| Level | Rule | Example |
|---|---|---|
| L1_category | category appears once in the image | the skirt |
| L2_one_attr | category once, + 1 attribute | the mini skirt |
| L3_two_attr | category once, + 2 attributes | the mini pleat skirt |
| L4_disambig | category appears 2+ times; 1 attribute that only the target has | the mini skirt (next to a maxi skirt) |

8. **Sampling.** At most 1 query per image per level, at most 300 per level, shuffled with seed 0 → up to
   1,200 queries. The script prints how many were available and kept per level.
9. **Check by eye.** `data/preview_queries.py` draws the box and query on random samples; review at least 24 before
   running the evaluation and note any systematic problem in the report.

## Output format (`data/queries_val.jsonl`, one JSON object per line)

| Field | Meaning |
|---|---|
| `id` | query id |
| `file_name`, `width`, `height` | image |
| `query` | the referring expression |
| `category`, `attributes` | what the query was built from |
| `level` | difficulty level |
| `gt_box` | ground-truth box, `[x1, y1, x2, y2]` in pixels |
| `same_category_in_image` | number of garments of this category in the image |

## Known limitations (discuss in the report)

- Colors are not Fashionpedia attributes, so generated queries never mention color, while real users often do.
- Template expressions are less varied than human language; a small set of hand-written queries on the same images
  can be added to measure this gap.
- Some attribute names are technical (`pleat`, `symmetrical`, `above-the-hip`) and read less naturally.
- Fashionpedia images are mostly fashion and street photos of people, so performance on flat-lay product photos is
  not measured.

#!/usr/bin/env python
"""Draw the ground-truth box and query on random samples, to check the generated test set by eye.

    python data/preview_queries.py --queries data/queries_val.jsonl --images-dir fashionpedia/test --out previews --n 24
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from PIL import Image, ImageDraw


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--queries", required=True)
    ap.add_argument("--images-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=24)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    recs = [json.loads(line) for line in open(a.queries)]
    random.Random(a.seed).shuffle(recs)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for rec in recs[: a.n]:
        img = Image.open(Path(a.images_dir) / rec["file_name"]).convert("RGB")
        d = ImageDraw.Draw(img)
        d.rectangle(rec["gt_box"], outline=(0, 200, 0), width=max(2, img.width // 200))
        d.rectangle((0, 0, img.width, 28), fill=(0, 0, 0))
        d.text((6, 6), f"[{rec['level']}] {rec['query']}", fill=(255, 255, 255))
        img.save(out / f"{rec['id']:04d}_{rec['level']}.jpg", quality=90)
    print(f"Saved {min(a.n, len(recs))} previews to {out}")


if __name__ == "__main__":
    main()

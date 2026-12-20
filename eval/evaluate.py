#!/usr/bin/env python
"""Evaluate a grounding model on the generated query set, using the SAME pipeline as the app.

For every (model, prompt template) it reports, per difficulty level:
  Acc@0.5, Acc@0.75   share of queries whose top-1 box has IoU >= 0.5 / 0.75 with the ground truth
  mIoU                mean IoU of the top-1 box
  not_found           share the app would answer "not found" at the configured accept threshold
  latency             median inference time per query

It also sweeps the acceptance threshold (coverage vs. accuracy of the accepted answers), which is how the app's
ACCEPT_THRESHOLD is chosen, and saves the worst failures as images for the report.

    python eval/evaluate.py --queries data/queries_val.jsonl --images-dir fashionpedia/test \
        --model grounding-dino --templates raw,photo,clothing,category_only --out results/gdino
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

from app.boxes import iou  # noqa: E402
from app.grounding import load_grounder  # noqa: E402
from app.postprocess import filter_contrastive, select, top1  # noqa: E402
from app.query import TEMPLATES, build_contrastive_prompt, build_prompt  # noqa: E402

# category_only: baseline that drops the attributes, keeps only "the <category>".
# contrastive: the raw prompt plus distractor garment names; boxes that match a distractor better are dropped.
SPECIAL_TEMPLATES = {"category_only", "contrastive"}
ABSENT = "L0_absent"  # queries for a garment that is not in the photo: correct answer = "not found"


def prompt_for(rec: dict, template: str) -> tuple[str, list[str], list[str]]:
    """(prompt, query words, distractors). Distractors are empty unless the template is contrastive."""
    if template == "category_only":
        return build_prompt(f"the {rec['category']}", "raw"), [], []
    if template == "contrastive":
        return build_contrastive_prompt(rec["query"], "raw")
    return build_prompt(rec["query"], template), [], []


def summarize(rows: list[dict]) -> dict:
    ious = [r["iou"] for r in rows]
    return {
        "n": len(rows),
        "acc@0.5": round(sum(i >= 0.5 for i in ious) / len(rows), 4) if rows else 0.0,
        "acc@0.75": round(sum(i >= 0.75 for i in ious) / len(rows), 4) if rows else 0.0,
        "mIoU": round(statistics.fmean(ious), 4) if rows else 0.0,
        "not_found": round(sum(r["app_status"] == "not_found" for r in rows) / len(rows), 4) if rows else 0.0,
        "ambiguous": round(sum(r["app_status"] == "ambiguous" for r in rows) / len(rows), 4) if rows else 0.0,
        "median_ms": round(statistics.median(r["ms"] for r in rows), 1) if rows else 0.0,
    }


def threshold_sweep(rows: list[dict]) -> list[dict]:
    """For each threshold: how many queries get an answer (coverage), how often that answer is right, and how
    often a query for an absent garment wrongly gets an answer (false_found, from the L0_absent queries)."""
    present = [r for r in rows if r["level"] != ABSENT]
    absent = [r for r in rows if r["level"] == ABSENT]
    out = []
    for t in [x / 20 for x in range(0, 17)]:  # 0.00 .. 0.80
        accepted = [r for r in present if r["score"] >= t]
        out.append({
            "threshold": t,
            "coverage": round(len(accepted) / len(present), 4) if present else 0.0,
            "acc_of_accepted@0.5": round(sum(r["iou"] >= 0.5 for r in accepted) / len(accepted), 4) if accepted else None,
            "false_found": round(sum(r["score"] >= t for r in absent) / len(absent), 4) if absent else None,
        })
    return out


def draw_failure(img: Image.Image, rec: dict, row: dict, path: Path) -> None:
    img = img.copy()
    d = ImageDraw.Draw(img)
    lw = max(2, img.width // 200)
    d.rectangle(rec["gt_box"], outline=(0, 200, 0), width=lw)
    if row["pred_box"]:
        d.rectangle(row["pred_box"], outline=(230, 30, 30), width=lw)
    d.rectangle((0, 0, img.width, 30), fill=(0, 0, 0))
    d.text((6, 6), f"{row['prompt']}  IoU={row['iou']:.2f} score={row['score']:.2f}  green=GT red=pred",
           fill=(255, 255, 255))
    img.save(path, quality=88)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--queries", required=True)
    ap.add_argument("--images-dir", required=True)
    ap.add_argument("--model", default="grounding-dino", choices=["grounding-dino", "owlv2", "demo"])
    ap.add_argument("--model-id", default="")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--templates", default="raw,category_only")
    ap.add_argument("--box-threshold", type=float, default=0.20)
    ap.add_argument("--text-threshold", type=float, default=0.20)
    ap.add_argument("--accept-threshold", type=float, default=0.35)
    ap.add_argument("--limit", type=int, default=0, help="evaluate only the first N queries (0 = all)")
    ap.add_argument("--save-failures", type=int, default=30)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    templates = [t.strip() for t in a.templates.split(",") if t.strip()]
    for t in templates:
        if t not in TEMPLATES and t not in SPECIAL_TEMPLATES:
            sys.exit(f"Unknown template {t!r}. Choose from {sorted(TEMPLATES) + sorted(SPECIAL_TEMPLATES)}")

    recs = [json.loads(line) for line in open(a.queries)]
    if a.limit:
        recs = recs[: a.limit]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    grounder = load_grounder(a.model, a.model_id, a.device, a.box_threshold, a.text_threshold)
    print(f"Model: {grounder.model_id} on {grounder.device}; {len(recs)} queries; templates: {templates}")

    rows: list[dict] = []
    images: dict[str, Image.Image] = {}
    for i, rec in enumerate(recs):
        if rec["file_name"] not in images:
            images.clear()  # queries are not sorted by image; keep memory flat
            img = ImageOps.exif_transpose(Image.open(Path(a.images_dir) / rec["file_name"])).convert("RGB")
            images[rec["file_name"]] = img
        img = images[rec["file_name"]]
        w, h = img.size
        for t in templates:
            prompt, query_words, distractors = prompt_for(rec, t)
            start = time.perf_counter()
            cands = grounder.predict(img, prompt)
            ms = (time.perf_counter() - start) * 1000
            if distractors:
                cands = filter_contrastive(cands, query_words, distractors)
            best = top1(cands, w, h)
            sel = select(cands, w, h, a.accept_threshold, 0.05, 0.5)
            rows.append({
                "id": rec["id"], "level": rec["level"], "template": t, "prompt": prompt,
                "category": rec["category"], "file_name": rec["file_name"],
                "iou": iou(best.box, tuple(rec["gt_box"])) if best and rec["gt_box"] else 0.0,
                "score": best.score if best else 0.0,
                "pred_box": [round(v, 1) for v in best.box] if best else None,
                "app_status": sel.status, "ms": ms,
            })
        if (i + 1) % 50 == 0:
            print(f"  {i + 1}/{len(recs)}")

    with open(out / "predictions.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    groups: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for r in rows:
        groups[(r["template"], r["level"])].append(r)
        if r["level"] != ABSENT:  # ALL = queries whose garment is present, comparable with earlier runs
            groups[(r["template"], "ALL")].append(r)
    summary = {
        "model": grounder.model_id,
        "accept_threshold": a.accept_threshold,
        "results": [{"template": t, "level": lv, **summarize(rs)} for (t, lv), rs in sorted(groups.items())],
        "threshold_sweep": {t: threshold_sweep([r for r in rows if r["template"] == t]) for t in templates},
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))

    print(f"\n{'template':14s} {'level':12s} {'n':>5s} {'acc@.5':>7s} {'acc@.75':>8s} {'mIoU':>6s} {'notfound':>9s} {'ms':>7s}")
    for r in summary["results"]:
        print(f"{r['template']:14s} {r['level']:12s} {r['n']:5d} {r['acc@0.5']:7.3f} {r['acc@0.75']:8.3f} "
              f"{r['mIoU']:6.3f} {r['not_found']:9.3f} {r['median_ms']:7.1f}")

    print("For L0_absent the gt is 'not found': read the notfound column as accuracy (higher is better).")

    if a.save_failures:
        fail_dir = out / "failures"
        fail_dir.mkdir(exist_ok=True)
        by_id = {rec["id"]: rec for rec in recs}
        worst = sorted((r for r in rows if r["template"] == templates[0] and r["level"] != ABSENT),
                       key=lambda r: r["iou"])[: a.save_failures]
        for r in worst:
            rec = by_id[r["id"]]
            img = ImageOps.exif_transpose(Image.open(Path(a.images_dir) / rec["file_name"])).convert("RGB")
            draw_failure(img, rec, r, fail_dir / f"{r['level']}_{r['id']:04d}.jpg")
        print(f"Saved {len(worst)} failure cases to {fail_dir}")
    print(f"Results saved to {out}")


if __name__ == "__main__":
    main()

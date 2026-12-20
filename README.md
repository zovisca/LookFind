# LookFind: Language-Guided Clothing Localization

Tugas Besar Visi Komputer — **Visual Grounding track**.

Upload an outfit photo, type a description of one item (*"the striped long-sleeve shirt"*, *"the mini skirt"*),
and LookFind draws a box around the item that matches. It is built for online shoppers who see an outfit and want
to point at one specific garment, which a fixed-class detector cannot do when the difference is in attributes
(pattern, length, sleeves) or when several garments of the same type are in the photo.

| Part | What it does |
|---|---|
| `backend/` | FastAPI server: image and query checks, Grounding DINO / OWLv2 inference, answer selection (found / ambiguous / not found) |
| `frontend/` | React + TypeScript + Vite web app: upload, query, box overlay, candidate list, download |
| `data/` | Builds the referring-expression test set from Fashionpedia annotations (no manual labeling) |
| `eval/` | Accuracy@IoU per difficulty level, prompt templates, model comparison, threshold sweep, failure cases |
| `notebooks/` | Google Colab notebook that downloads the data and runs all experiments on a GPU |
| `docs/` | Dataset protocol |

## How it works

```
photo + "find the striped shirt!"
  │
  ├─ image check     format (JPG/PNG/WEBP), size, EXIF rotation, RGB, downscale to 1333 px
  ├─ query check     normalize, strip command words ("find", "show me"), reject empty/too long  -> "the striped shirt"
  ├─ prompt          template from the evaluation                                             -> "the striped shirt."
  ├─ model           Grounding DINO (default) or OWLv2                                         -> scored boxes
  └─ selection       clip, drop tiny / whole-image boxes, NMS, then
                     best < threshold                 -> not_found (closest guesses shown)
                     rival with close score elsewhere -> ambiguous (user adds a detail)
                     otherwise                        -> found
```

The app and the evaluation use the same code (`backend/app/`), so the reported numbers describe the real app.

## Run it locally (macOS / Linux)

You need Python 3.10–3.12 and Node.js 18+. The model (~700 MB for Grounding DINO tiny) is downloaded from
Hugging Face the first time the server starts.

One-time setup, from the project folder:

```bash
python3 -m venv .venv
.venv/bin/pip install -r backend/requirements.txt
cd frontend && npm install && npm run build && cd ..
```

Start the server:

```bash
.venv/bin/uvicorn app.main:app --app-dir backend --port 8000
```

Open <http://localhost:8000>. One server provides both the website and the API.

On Windows (PowerShell) use `py -3.11 -m venv .venv` and `.venv\Scripts\...` instead of `.venv/bin/...`.

### Interface work without the model

```bash
MODEL_NAME=demo .venv/bin/uvicorn app.main:app --app-dir backend --reload --port 8000   # terminal 1, fake boxes
cd frontend && npm run dev                                                              # terminal 2
```

Open <http://localhost:5173>. Vite forwards `/api` to port 8000.

## API

- `GET /api/health` — whether a model is loaded, which one, and on which device.
- `POST /api/ground` — multipart fields `file` (JPG, PNG or WEBP) and `query` (text). Returns `status`
  (`found`, `ambiguous`, `not_found`), the best box, up to 3 alternatives (coordinates in the original image), the
  prompt sent to the model, and the inference time.

Errors return `{"detail": {"code": ..., "message": ...}}` with codes `empty_query`, `invalid_query`,
`query_too_long`, `empty_file`, `invalid_image`, `unsupported_type`, `image_too_small`, `image_too_large`,
`file_too_large`, `model_unavailable`, `inference_failed`.

Uploaded images are processed in memory and never saved.

## Settings (environment variables)

| Variable | Default | Meaning |
|---|---|---|
| `MODEL_NAME` | `grounding-dino` | `grounding-dino`, `owlv2`, or `demo` (fake boxes) |
| `MODEL_ID` | per model | Hugging Face id, e.g. `IDEA-Research/grounding-dino-base` |
| `DEVICE` | `auto` | `auto` (CUDA if available, else CPU), `cpu`, `cuda`, `mps` |
| `BOX_THRESHOLD` | `0.20` | minimum box score returned by the model |
| `TEXT_THRESHOLD` | `0.20` | Grounding DINO text-token threshold |
| `ACCEPT_THRESHOLD` | `0.35` | best box below this → "not found" (**set from the threshold sweep**) |
| `AMBIGUITY_MARGIN` | `0.05` | a separate box within this score of the best → "ambiguous" |
| `AMBIGUITY_IOU` | `0.50` | boxes overlapping more than this are the same item, not rivals |
| `PROMPT_TEMPLATE` | `raw` | `raw`, `photo` or `clothing` (**set from the evaluation**) |
| `MAX_UPLOAD_MB` | `10` | upload limit |
| `MAX_SIDE` | `1333` | larger photos are downscaled before inference |

## Evaluation

Run `notebooks/LookFind_Colab.ipynb` in Google Colab with a GPU. It:

1. downloads the Fashionpedia validation split,
2. builds `data/queries_val.jsonl` with four difficulty levels (`docs/DATASET.md`),
3. evaluates Grounding DINO tiny (prompt templates and a category-only baseline), Grounding DINO base, and OWLv2,
4. saves tables, a threshold-sweep plot and failure-case images in `results/`.

Metrics: Accuracy@IoU 0.5 and 0.75, mean IoU, "not found" rate at the app threshold, median latency — reported
per difficulty level (L1 category only → L4 telling apart two garments of the same type).

Results table: *(fill in after running the notebook)*

| Model | Template | L1 | L2 | L3 | L4 | All | ms |
|---|---|---|---|---|---|---|---|
| Grounding DINO tiny | raw | | | | | | |
| Grounding DINO tiny | category_only | | | | | | |
| Grounding DINO base | raw | | | | | | |
| OWLv2 | raw | | | | | | |

## Tests

```bash
.venv/bin/python -m pytest backend/tests -q
npm --prefix frontend run typecheck
```

The API tests use a fake model, so they run without downloading Grounding DINO.

## Licenses and attribution

- **This project's code**: MIT (see `LICENSE`).
- **Grounding DINO** (IDEA-Research): Apache-2.0. Liu et al., *Grounding DINO: Marrying DINO with Grounded
  Pre-Training for Open-Set Object Detection*, ECCV 2024.
- **OWLv2** (Google): Apache-2.0. Minderer et al., *Scaling Open-Vocabulary Object Detection*, NeurIPS 2023.
- **Hugging Face Transformers**: Apache-2.0. Model loading and post-processing in `backend/app/grounding.py`
  follow the usage in the Transformers documentation (marked in the file).
- **Fashionpedia**: annotations CC BY 4.0. Jia et al., *Fashionpedia: Ontology, Segmentation, and an Attribute
  Localization Dataset*, ECCV 2020. The dataset is not stored in this repository; the notebook downloads it.

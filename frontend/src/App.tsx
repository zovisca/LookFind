import { useEffect, useMemo, useRef, useState } from "react";
import { ApiError, checkFile, getHealth, ground } from "./api";
import ResultImage from "./components/ResultImage";
import ResultPanel from "./components/ResultPanel";
import UploadArea from "./components/UploadArea";
import type { Candidate, GroundResponse, Health } from "./types";

const EXAMPLES = ["the striped shirt", "the mini skirt", "the long-sleeve jacket", "the bag", "the maxi dress"];

export default function App() {
  const [health, setHealth] = useState<Health | null>(null);
  const [file, setFile] = useState<File | null>(null);
  const [preview, setPreview] = useState<string>("");
  const [size, setSize] = useState({ w: 0, h: 0 });
  const [query, setQuery] = useState("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string>("");
  const [result, setResult] = useState<GroundResponse | null>(null);
  const [selected, setSelected] = useState(0);
  const abort = useRef<AbortController | null>(null);

  useEffect(() => {
    getHealth()
      .then(setHealth)
      .catch(() => setHealth({ status: "model_unavailable", model: null, model_id: null, device: null, prompt_template: "", error: "Cannot reach the server." }));
  }, []);

  useEffect(() => {
    return () => {
      if (preview) URL.revokeObjectURL(preview);
    };
  }, [preview]);

  const candidates: Candidate[] = useMemo(
    () => (result ? [...(result.best ? [result.best] : []), ...result.alternatives] : []),
    [result],
  );

  function pickFile(f: File) {
    const problem = checkFile(f);
    if (problem) {
      setError(problem);
      return;
    }
    const url = URL.createObjectURL(f);
    const img = new Image();
    img.onload = () => setSize({ w: img.naturalWidth, h: img.naturalHeight });
    img.onerror = () => setError("The file could not be read as an image.");
    img.src = url;
    setFile(f);
    setPreview(url);
    setResult(null);
    setError("");
  }

  async function submit(text = query) {
    if (!file) return setError("Upload a photo first.");
    if (!text.trim()) return setError("Describe the item you are looking for, for example 'the striped shirt'.");
    abort.current?.abort();
    abort.current = new AbortController();
    setLoading(true);
    setError("");
    try {
      const r = await ground(file, text, abort.current.signal);
      setResult(r);
      setSelected(0);
      setSize({ w: r.image_width, h: r.image_height });
    } catch (e) {
      if ((e as Error).name === "AbortError") return;
      setResult(null);
      setError(e instanceof ApiError ? e.message : "Something went wrong. Please try again.");
    } finally {
      setLoading(false);
    }
  }

  function download() {
    if (!preview || !result) return;
    const img = new Image();
    img.onload = () => {
      const canvas = document.createElement("canvas");
      canvas.width = img.naturalWidth;
      canvas.height = img.naturalHeight;
      const ctx = canvas.getContext("2d")!;
      ctx.drawImage(img, 0, 0);
      const c = candidates[selected];
      if (c) {
        const lw = Math.max(3, Math.round(Math.max(canvas.width, canvas.height) / 250));
        ctx.lineWidth = lw;
        ctx.strokeStyle = "#ff4d6d";
        ctx.strokeRect(c.box.x1, c.box.y1, c.box.x2 - c.box.x1, c.box.y2 - c.box.y1);
        ctx.font = `${lw * 6}px sans-serif`;
        ctx.fillStyle = "#ff4d6d";
        ctx.fillText(`${result.query} (${(c.score * 100).toFixed(0)}%)`, c.box.x1, Math.max(lw * 6, c.box.y1 - lw));
      }
      canvas.toBlob((blob) => {
        if (!blob) return;
        const a = document.createElement("a");
        a.href = URL.createObjectURL(blob);
        a.download = "lookfind-result.png";
        a.click();
        URL.revokeObjectURL(a.href);
      }, "image/png");
    };
    img.src = preview;
  }

  return (
    <div className="app">
      <header>
        <h1>
          Look<span>Find</span>
        </h1>
        <p>Upload an outfit photo, describe one item, and LookFind points to it.</p>
        {health && (
          <span className={`health ${health.status}`}>
            {health.status === "ok" ? `Model: ${health.model_id} (${health.device})` : `Model unavailable: ${health.error ?? ""}`}
          </span>
        )}
      </header>

      <main>
        <section className="left">
          {!preview ? (
            <UploadArea onFile={pickFile} />
          ) : (
            <>
              <ResultImage
                src={preview}
                width={size.w}
                height={size.h}
                candidates={candidates}
                selected={selected}
                dimOutside={result?.status !== "not_found"}
                onSelect={setSelected}
              />
              <UploadArea onFile={pickFile} compact />
            </>
          )}
        </section>

        <section className="right">
          <form
            className="query"
            onSubmit={(e) => {
              e.preventDefault();
              submit();
            }}
          >
            <label htmlFor="q">What are you looking for?</label>
            <div className="row">
              <input
                id="q"
                value={query}
                maxLength={200}
                placeholder="e.g. the striped long-sleeve shirt"
                onChange={(e) => setQuery(e.target.value)}
                disabled={loading}
              />
              <button type="submit" disabled={loading || !file}>
                {loading ? "Searching…" : "Find"}
              </button>
            </div>
            <div className="examples">
              {EXAMPLES.map((ex) => (
                <button
                  type="button"
                  key={ex}
                  disabled={loading || !file}
                  onClick={() => {
                    setQuery(ex);
                    submit(ex);
                  }}
                >
                  {ex}
                </button>
              ))}
            </div>
            <p className="hint">Describe the item with its type plus a detail such as pattern, length or sleeves. English works best.</p>
          </form>

          {error && <div className="error">{error}</div>}
          {loading && <div className="loading">Running the grounding model…</div>}
          {result && !loading && (
            <ResultPanel result={result} candidates={candidates} selected={selected} onSelect={setSelected} onDownload={download} />
          )}
        </section>
      </main>

      <footer>
        Tugas Besar Visi Komputer · Visual Grounding with Grounding DINO · Dataset: Fashionpedia (CC BY 4.0)
      </footer>
    </div>
  );
}

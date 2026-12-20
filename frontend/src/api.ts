import type { GroundResponse, Health } from "./types";

export const MAX_UPLOAD_MB = 10;
export const ACCEPTED_TYPES = ["image/jpeg", "image/png", "image/webp"];

export class ApiError extends Error {
  constructor(public code: string, message: string) {
    super(message);
  }
}

async function parseError(res: Response): Promise<ApiError> {
  try {
    const body = await res.json();
    const d = body?.detail;
    if (d && typeof d === "object") return new ApiError(d.code ?? "error", d.message ?? res.statusText);
  } catch {
    /* not JSON */
  }
  return new ApiError("http_" + res.status, `The server answered with an error (${res.status}).`);
}

export async function getHealth(): Promise<Health> {
  const res = await fetch("/api/health");
  if (!res.ok) throw await parseError(res);
  return res.json();
}

export async function ground(file: File, query: string, signal?: AbortSignal): Promise<GroundResponse> {
  const form = new FormData();
  form.append("file", file);
  form.append("query", query);
  let res: Response;
  try {
    res = await fetch("/api/ground", { method: "POST", body: form, signal });
  } catch (e) {
    if ((e as Error).name === "AbortError") throw e;
    throw new ApiError("network", "Cannot reach the server. Is the backend running on port 8000?");
  }
  if (!res.ok) throw await parseError(res);
  return res.json();
}

/** Checks done in the browser before uploading (the server checks again). */
export function checkFile(file: File): string | null {
  if (!ACCEPTED_TYPES.includes(file.type)) return "Unsupported file type. Use a JPG, PNG or WEBP image.";
  if (file.size > MAX_UPLOAD_MB * 1024 * 1024) return `The file is too large. The limit is ${MAX_UPLOAD_MB} MB.`;
  if (file.size === 0) return "The file is empty.";
  return null;
}

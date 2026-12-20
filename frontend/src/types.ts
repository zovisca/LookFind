export interface Box {
  x1: number;
  y1: number;
  x2: number;
  y2: number;
}

export interface Candidate {
  box: Box;
  score: number;
  label: string;
}

export type Status = "found" | "ambiguous" | "not_found";

export interface GroundResponse {
  status: Status;
  message: string;
  query: string;
  prompt: string;
  best: Candidate | null;
  alternatives: Candidate[];
  image_width: number;
  image_height: number;
  inference_ms: number;
  model: string;
  accept_threshold: number;
}

export interface Health {
  status: "ok" | "model_unavailable";
  model: string | null;
  model_id: string | null;
  device: string | null;
  prompt_template: string;
  error: string | null;
}

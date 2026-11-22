import type { Experiment, Model, Prediction } from "./ecg";

export const apiUrl = process.env.NEXT_PUBLIC_API_URL?.replace(/\/$/, "") || "";
export type Health = { models: Model[]; device: string; checkpoint: string; retraining: boolean };

async function request<T>(path: string, init: RequestInit = {}, timeout = 8000): Promise<T> {
  const response = await fetch(apiUrl + "/api/" + path, { ...init, signal: AbortSignal.timeout(timeout) });
  if (!response.ok) {
    const body = await response.json().catch(() => ({}));
    throw new Error(typeof body.detail === "string" ? body.detail : "The API returned status " + response.status + ".");
  }
  return response.json() as Promise<T>;
}

export const health = () => request<Health>("health");
const json = { "Content-Type": "application/json" };

export function apiPredict(signal: number[], model: Model, denoise: boolean) {
  return request<Prediction>("predict", {
    method: "POST", headers: json,
    body: JSON.stringify({ signal, model_name: model, denoise, include_saliency: true }),
  });
}

export async function apiBatch(rows: number[][], model: Model, denoise: boolean) {
  const form = new FormData();
  const csv = rows.map((row) => row.join(",")).join("\n");
  form.set("file", new Blob([csv], { type: "text/csv" }), "beats.csv");
  form.set("model_name", model);
  form.set("denoise", String(denoise));
  const response = await request<{ predictions: Prediction[] }>("predict-batch", { method: "POST", body: form }, 120000);
  return response.predictions;
}

export function train(file: File, epochs: number, lr: number, freeze: boolean, key: string) {
  const body = new FormData();
  body.set("file", file);
  body.set("epochs", String(epochs));
  body.set("lr", String(lr));
  body.set("freeze_cnn", String(freeze));
  return request<Experiment>("retrain", { method: "POST", headers: { "X-Retrain-Key": key }, body }, 240000);
}

export function activate(checkpoint: string, key: string) {
  return request<{ checkpointId: string }>("activate-checkpoint", {
    method: "POST", headers: { ...json, "X-Retrain-Key": key },
    body: JSON.stringify({ checkpoint_id: checkpoint }),
  });
}

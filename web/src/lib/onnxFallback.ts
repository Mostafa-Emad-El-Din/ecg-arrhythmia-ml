import type { InferenceSession } from "onnxruntime-web";
import { beatLength, type Prediction } from "./ecg";

async function initialize() {
  const ort = await import("onnxruntime-web/wasm");
  ort.env.wasm.numThreads = 1;
  ort.env.wasm.wasmPaths = new URL("/runtime/", window.location.origin).href;
  const session = await ort.InferenceSession.create("/models/hybrid_cnn_bilstm.onnx", { executionProviders: ["wasm"] });
  return { ort, session };
}

let active: Promise<{ ort: typeof import("onnxruntime-web/wasm"); session: InferenceSession }> | undefined;

export async function predictBrowser(beat: number[]): Promise<Prediction> {
  active ??= initialize().catch((error) => {
    active = undefined;
    throw error;
  });
  const { ort, session } = await active;
  const started = performance.now();
  const lo = Math.min(...beat);
  const span = Math.max(Math.max(...beat) - lo, 1e-6);
  const signal = new ort.Tensor("float32", Float32Array.from(beat, (value) => (value - lo) / span), [1, 1, beatLength]);
  const result = await session.run({ signal });
  const probabilities = Array.from(result.probabilities.data as Float32Array);
  const attention = result.attention?.data as Float32Array | undefined;
  let saliency: number[] | undefined;
  if (attention?.length) {
    const floor = Math.min(...attention);
    const range = Math.max(Math.max(...attention) - floor, 1e-8);
    saliency = Array.from({ length: beatLength }, (_, i) => {
      const pos = (i * (attention.length - 1)) / (beatLength - 1);
      const left = Math.floor(pos);
      const value = attention[left] + (attention[Math.ceil(pos)] - attention[left]) * (pos - left);
      return (value - floor) / range;
    });
  }
  return {
    label: probabilities.indexOf(Math.max(...probabilities)),
    probabilities,
    latencyMs: performance.now() - started,
    saliency,
    attribution: saliency ? "Model attention" : undefined,
  };
}

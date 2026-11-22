import type { InferenceSession } from "onnxruntime-web";
import { beatLength, type Model, type Prediction } from "./ecg";
import { extractFeatures, normalizeBeat } from "./ecgFeatures";

const browserModels = {
  svm: { file: "svm.onnx.gz", input: "features" },
  rf: { file: "rf.onnx.gz", input: "features" },
  xgb: { file: "xgb.onnx.gz", input: "features" },
  mlp: { file: "mlp.onnx", input: "signal" },
  cnn: { file: "cnn.onnx", input: "signal" },
  hybrid: { file: "hybrid_cnn_bilstm.onnx", input: "signal" },
} as const satisfies Record<Model, { file: string; input: "features" | "signal" }>;

type Runtime = typeof import("onnxruntime-web/wasm");
let runtime: Promise<Runtime> | undefined;
const sessions = new Map<Model, Promise<InferenceSession>>();

function getRuntime() {
  runtime ??= import("onnxruntime-web/wasm").then((ort) => {
    ort.env.wasm.numThreads = 1;
    ort.env.wasm.wasmPaths = new URL("/runtime/", window.location.origin).href;
    return ort;
  }).catch((error) => {
    runtime = undefined;
    throw error;
  });
  return runtime;
}

async function loadModelFile(file: string) {
  const response = await fetch("/models/" + file);
  if (!response.ok || !response.body) throw new Error("Couldn’t load the selected model. Try again.");
  if (file.endsWith(".gz")) {
    const decompressed = response.body.pipeThrough(new DecompressionStream("gzip"));
    return new Uint8Array(await new Response(decompressed).arrayBuffer());
  }
  return new Uint8Array(await response.arrayBuffer());
}

function loadSession(name: Model, ort: Runtime) {
  let pending = sessions.get(name);
  if (!pending) {
    pending = loadModelFile(browserModels[name].file)
      .then((model) => ort.InferenceSession.create(model, { executionProviders: ["wasm"] }))
      .catch((error) => {
        sessions.delete(name);
        throw error;
      });
    sessions.set(name, pending);
  }
  return pending;
}

export async function prepareBrowserModel(name: Model) {
  const ort = await getRuntime();
  const session = await loadSession(name, ort);
  const input = browserModels[name].input;
  const fetches = name === "hybrid" ? ["probabilities", "attention"] : ["probabilities"];

  return async (beat: number[]): Promise<Prediction> => {
    const started = performance.now();
    const signal = normalizeBeat(beat);
    const values = input === "features" ? extractFeatures(signal) : signal;
    const shape = input === "features" ? [1, values.length] : [1, 1, beatLength];
    const tensor = new ort.Tensor("float32", values, shape);
    const result = await session.run({ [input]: tensor }, fetches);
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
  };
}

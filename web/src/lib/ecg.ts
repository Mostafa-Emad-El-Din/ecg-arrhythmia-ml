export const beatLength = 187;
export const sampleRate = 125;
export const classCodes = ["N", "S", "V", "F", "Q"] as const;
export const classNames = ["Normal", "Supraventricular ectopic", "Ventricular ectopic", "Fusion", "Unclassifiable or paced"];
export const classColors = ["#1f7a5c", "#7a5af8", "#c9533b", "#b87d14", "#356ac3"];
export const models = {
  svm: "RBF SVM",
  rf: "Random Forest",
  xgb: "XGBoost",
  mlp: "MLP",
  cnn: "1D CNN",
  hybrid: "Hybrid CNN BiLSTM",
};
export type Model = keyof typeof models;
export type Prediction = {
  label: number;
  probabilities: number[];
  latencyMs: number;
  saliency?: number[] | null;
  attribution?: string | null;
  waveform?: number[];
};
export type Scores = {
  macroF1: number;
  balancedAccuracy: number;
  recall: number[];
};
export type Benchmark = {
  models: (Scores & {
    id: Model; accuracy: number; prAuc: number; confusion: number[][];
    latencyMs: number; latencyP95Ms: number; trainingSeconds: number; sizeMb: number; beatsPerSecond: number;
    noise: Record<string, number>;
  })[];
  testRows: number;
  training: { mode: string; train_rows: number; epoch_limit: number; svm: string };
  ptbTransfer: { rocAuc: number; f1: number; trainRows: number; testRows: number } | null;
  imbalance: { method: string; macroF1: number; sRecall: number; fRecall: number }[];
};
export type Dataset = { train: number[]; test: number[]; sampleRate: number; samplesPerBeat: number };
export type Experiment = { before: Scores; after: Scores; seconds: number; checkpointId: string; validationRows: number };

export function parseCsv(csv: string, labeled = false) {
  const columns = beatLength + Number(labeled);
  const limit = labeled ? 2000 : 1000;
  const expected = labeled ? "187 samples and a label" : "187 samples";
  const lines = Array.from(csv.replace(/^\uFEFF/, "").split(/\r\n|\n|\r/).entries())
    .filter(([, line]) => line.trim() !== "");
  if (!lines.length) throw new Error("The CSV contains no heartbeat rows.");
  if (lines.length > limit || (labeled && lines.length < 10)) throw new Error(labeled ? "Choose a CSV with 10–2,000 beats." : "Choose a CSV with at most 1,000 beats.");
  return lines.map(([index, line]) => {
    const values = line.split(",").map((part) => {
      const field = part.trim();
      if (part.startsWith('"') && field.endsWith('"')) return field.slice(1, -1).trim();
      return field;
    });
    const row = values.map(Number);
    if (row.length !== columns || values.some((part) => !/^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:e[+-]?\d+)?$/i.test(part)) ||
      row.some((value) => !Number.isFinite(Math.fround(value)))) {
      throw new Error("Row " + (index + 1) + " needs " + expected + " in comma-separated numeric columns.");
    }
    if (labeled && (!Number.isInteger(row[beatLength]) || row[beatLength] < 0 || row[beatLength] > 4)) {
      throw new Error("Row " + (index + 1) + " has a label outside 0–4.");
    }
    return row;
  });
}

export function percent(value: number) {
  return (value * 100).toFixed(1) + "%";
}

export function errorMessage(error: unknown) {
  return error instanceof Error ? error.message : "Something went wrong. Try again.";
}

export async function getAsset<T>(path: string, kind: "json" | "text" = "json"): Promise<T> {
  const response = await fetch(path);
  if (!response.ok) throw new Error("This project asset is unavailable.");
  return (kind === "json" ? await response.json() : await response.text()) as T;
}

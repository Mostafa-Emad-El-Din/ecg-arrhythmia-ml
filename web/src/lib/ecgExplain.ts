import { classCodes, classNames, models, sampleRate, type Model, type Prediction } from "./ecg";
import { normalizeBeat } from "./ecgFeatures";

export type BeatExplanation = {
  verdict: "good" | "abnormal";
  headline: string;
  summary: string;
  reasons: string[];
  metrics: {
    peakMs: number;
    baselineMedian: number;
    sharpnessRatio: number;
    marginPct: number;
  };
};

const classDescriptions: Record<number, string> = {
  0: "Normal sinus beat (Class N). The waveform follows expected depolarization timing with a clean, localized peak and stable recovery.",
  1: "Supraventricular ectopic beat (Class S). This pattern indicates an early or atypical impulse originating above the ventricles, often altering early beat timing.",
  2: "Ventricular ectopic beat (Class V). This pattern reflects an abnormal beat originating in the ventricles, typically showing wider or shifted waveform energy.",
  3: "Fusion beat (Class F). This occurs when a normal supraventricular impulse and a ventricular impulse merge, creating a hybrid morphology.",
  4: "Unclassifiable or paced beat (Class Q). The trace shows either pacemaker activity or irregular morphology outside standard sinus and ectopic templates.",
};

function median(values: number[]): number {
  const sorted = [...values].sort((a, b) => a - b);
  const mid = Math.floor(sorted.length / 2);
  return sorted.length % 2 === 0 ? (sorted[mid - 1] + sorted[mid]) / 2 : sorted[mid];
}

export function explainPrediction(
  beat: number[],
  prediction: Prediction,
  modelId: Model,
): BeatExplanation {
  const normalized = Array.from(normalizeBeat(beat));
  const label = prediction.label;
  const isGood = label === 0;
  const probs = prediction.probabilities;
  const topProb = probs[label] ?? 0;

  // Find runner-up class for confidence margin
  let runnerUpIdx = 0;
  let runnerUpProb = -1;
  for (let i = 0; i < probs.length; i++) {
    if (i !== label && probs[i] > runnerUpProb) {
      runnerUpProb = probs[i];
      runnerUpIdx = i;
    }
  }
  const marginPct = Math.max(0, (topProb - Math.max(0, runnerUpProb)) * 100);

  // Peak timing in milliseconds (at 125 Hz)
  let peakIndex = 0;
  for (let i = 1; i < normalized.length; i++) {
    if (normalized[i] > normalized[peakIndex]) peakIndex = i;
  }
  const peakMs = Math.round((peakIndex * 1000) / sampleRate);

  // Baseline stability and QRS energy concentration around the peak
  const baselineMedian = median(normalized);
  const totalEnergy = normalized.reduce((acc, v) => acc + (v - baselineMedian) ** 2, 0);
  const windowRadius = 10; // ~80ms around the peak
  let peakWindowEnergy = 0;
  for (
    let i = Math.max(0, peakIndex - windowRadius);
    i <= Math.min(normalized.length - 1, peakIndex + windowRadius);
    i++
  ) {
    peakWindowEnergy += (normalized[i] - baselineMedian) ** 2;
  }
  const sharpnessRatio = totalEnergy > 1e-6 ? peakWindowEnergy / totalEnergy : 0;

  // Tail variance (last 30% of beat) to check recovery/baseline drift
  const tailStart = Math.floor(normalized.length * 0.7);
  const tail = normalized.slice(tailStart);
  const tailMean = tail.reduce((a, b) => a + b, 0) / Math.max(tail.length, 1);
  const tailStd = Math.sqrt(
    tail.reduce((acc, v) => acc + (v - tailMean) ** 2, 0) / Math.max(tail.length, 1),
  );

  const headline = isGood
    ? "Normal heartbeat pattern (Good)"
    : `${classNames[label]} detected (Needs review)`;

  const confidenceTone =
    topProb >= 0.85
      ? "high confidence"
      : topProb >= 0.6
        ? "moderate confidence"
        : "borderline confidence";

  const summary = `${models[modelId]} classified this beat as ${classCodes[label]} (${classNames[label]}) with ${(topProb * 100).toFixed(1)}% ${confidenceTone}. ${classDescriptions[label]}`;

  const reasons: string[] = [];

  if (sharpnessRatio >= 0.55) {
    reasons.push(
      `Focused depolarization peak at ${peakMs} ms (${Math.round(sharpnessRatio * 100)}% of signal energy is concentrated around the R peak), indicating a crisp QRS complex.`,
    );
  } else {
    reasons.push(
      `Broader waveform energy distribution (${Math.round(sharpnessRatio * 100)}% near the ${peakMs} ms peak), meaning substantial deflection appears outside the primary spike.`,
    );
  }

  if (tailStd < 0.08) {
    reasons.push(
      `Steady post beat recovery with low baseline variation (tail spread ${tailStd.toFixed(3)}), consistent with a clean return to baseline.`,
    );
  } else {
    reasons.push(
      `Elevated late segment variation (tail spread ${tailStd.toFixed(3)}), suggesting prolonged repolarization, baseline drift, or secondary wave activity.`,
    );
  }

  reasons.push(
    `Decision margin is ${marginPct.toFixed(1)} percentage points ahead of the next closest class (${classCodes[runnerUpIdx]} at ${(Math.max(0, runnerUpProb) * 100).toFixed(1)}%).`,
  );

  return {
    verdict: isGood ? "good" : "abnormal",
    headline,
    summary,
    reasons,
    metrics: {
      peakMs,
      baselineMedian,
      sharpnessRatio,
      marginPct,
    },
  };
}

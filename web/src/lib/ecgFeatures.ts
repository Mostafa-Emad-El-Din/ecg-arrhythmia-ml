const db4Low = Float32Array.of(
  -0.010597401785069032, 0.0328830116668852, 0.030841381835560764, -0.18703481171909309,
  -0.027983769416859854, 0.6308807679298589, 0.7148465705529157, 0.2303778133088965,
);
const db4High = db4Low.map((_, index) => db4Low[db4Low.length - 1 - index] * (index % 2 ? 1 : -1));
const f32 = Math.fround;

export function normalizeBeat(beat: number[]): Float32Array {
  const samples = Float32Array.from(beat);
  const low = Math.min(...samples);
  const width = Math.max(Math.max(...samples) - low, 1e-6);
  return samples.map((value) => (value - low) / width);
}

function sum(values: Float32Array) {
  return values.reduce((total, value) => total + value, 0);
}

function mean(values: Float32Array) {
  return f32(sum(values) / values.length);
}

function standardDeviation(values: Float32Array, center = mean(values)) {
  const squares = values.map((value) => f32(value - center) ** 2);
  return f32(Math.sqrt(mean(squares)));
}

function quantile(sorted: Float32Array, fraction: number) {
  const index = (sorted.length - 1) * fraction;
  const left = Math.floor(index);
  return sorted[left] + (sorted[Math.ceil(index)] - sorted[left]) * (index - left);
}

function dwt(signal: Float32Array) {
  const length = Math.floor((signal.length + db4Low.length - 1) / 2);
  const approximation = new Float32Array(length);
  const detail = new Float32Array(length);
  for (let index = 0; index < length; index++) {
    let low = 0;
    let high = 0;
    for (let tap = 0; tap < db4Low.length; tap++) {
      const sampleIndex = 2 * index + 1 - tap;
      // PyWavelets' symmetric extension repeats the edge sample before reflecting.
      const reflected = sampleIndex < 0
        ? -sampleIndex - 1
        : Math.min(sampleIndex, 2 * signal.length - sampleIndex - 1);
      const sample = signal[reflected];
      low = f32(low + f32(sample * db4Low[tap]));
      high = f32(high + f32(sample * db4High[tap]));
    }
    approximation[index] = low;
    detail[index] = high;
  }
  return { approximation, detail };
}

export function extractFeatures(signal: Float32Array): Float32Array {
  // Keep the feature order in sync with src/preprocessing.py.
  const center = mean(signal);
  const deviation = standardDeviation(signal, center);
  const standardized = signal.map((value) => f32(value - center) / Math.max(deviation, f32(1e-6)));
  const signBit = (value: number) => value < 0 || Object.is(value, -0);
  let crossings = 0;
  let peak = 0;
  let area = 0;
  for (let i = 1; i < signal.length; i++) {
    if (signBit(standardized[i]) !== signBit(standardized[i - 1])) crossings++;
    if (signal[i] > signal[peak]) peak = i;
    area += f32(signal[i] + signal[i - 1]) / 2;
  }

  const sorted = signal.slice().sort();
  const low = sorted[0];
  const high = sorted[sorted.length - 1];
  const edges = signal.length - 1;
  const features = [
    center, deviation, low, high, high - low, quantile(sorted, 0.5),
    quantile(sorted, 0.75) - quantile(sorted, 0.25),
    mean(standardized.map((value) => value ** 3)),
    mean(standardized.map((value) => value ** 4)) - 3,
    Math.sqrt(mean(signal.map((value) => value ** 2))),
    crossings / edges, peak / edges, area / edges,
  ];

  let offset = 0;
  for (let i = 0; i < 5; i++) {
    const size = Math.floor(signal.length / 5) + Number(i < signal.length % 5);
    const segment = signal.subarray(offset, offset + size);
    features.push(mean(segment), standardDeviation(segment));
    offset += size;
  }

  let approximation = signal;
  const details: Float32Array[] = [];
  for (let level = 0; level < 4; level++) {
    const next = dwt(approximation);
    approximation = next.approximation;
    details.unshift(next.detail);
  }
  for (const band of [approximation, ...details]) {
    const squares = band.map((value) => value ** 2);
    const energy = f32(sum(squares));
    const scale = Math.max(energy, f32(1e-12));
    const entropy = -sum(squares.map((value) => {
      const probability = f32(value / scale);
      return probability * Math.log(probability + 1e-12);
    }));
    features.push(mean(band), standardDeviation(band), energy, Math.max(...band.map(Math.abs)), entropy);
  }
  return Float32Array.from(features);
}

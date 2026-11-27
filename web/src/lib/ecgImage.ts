import { beatLength, sampleRate } from "./ecg";

export const minStripSeconds = 0.2;
export const maxStripSeconds = beatLength / sampleRate;

type Run = {
  center: number;
  weight: number;
};

function luminance(r: number, g: number, b: number) {
  return 0.299 * r + 0.587 * g + 0.114 * b;
}

function estimateBackground(data: Uint8ClampedArray, width: number, height: number) {
  const samples: number[] = [];
  const stepX = Math.max(1, Math.floor(width / 64));
  const stepY = Math.max(1, Math.floor(height / 32));
  let minLuma = 255;

  for (let y = 0; y < height; y += stepY) {
    for (let x = 0; x < width; x += stepX) {
      const offset = (y * width + x) * 4;
      if (data[offset + 3] < 180) continue;
      const luma = luminance(data[offset], data[offset + 1], data[offset + 2]);
      samples.push(luma);
      if (luma < minLuma) minLuma = luma;
    }
  }

  if (!samples.length) return { bgLuma: 255, minLuma: 0 };
  samples.sort((a, b) => a - b);
  const bgLuma = samples[Math.floor(samples.length * 0.85)];
  return { bgLuma, minLuma };
}

export function extractImageBeat(image: ImageData, duration: number): number[] {
  if (!Number.isFinite(duration) || duration < minStripSeconds || duration > maxStripSeconds) {
    throw new Error("Enter a duration between 0.2 and 1.496 seconds.");
  }

  const { data, width, height } = image;
  const sampleCount = Math.round(duration * sampleRate);
  if (width < sampleCount || height < 24) {
    throw new Error("Use a larger crop with a clear ECG trace.");
  }

  const unreadable = "Couldn’t follow one ECG trace. Crop a single dark beat on a light background.";
  const { bgLuma, minLuma } = estimateBackground(data, width, height);
  const contrastThreshold = Math.max(35, Math.min(95, (bgLuma - minLuma) * 0.32));
  const maxBarHeight = Math.max(8, Math.floor(height * 0.65));

  const columns: (number | undefined)[] = Array(width).fill(undefined);
  let prevY: number | undefined;
  let firstX = -1;
  let lastX = -1;
  let found = 0;

  for (let x = 0; x < width; x++) {
    const runs: Run[] = [];
    let y = 0;

    while (y < height) {
      const offset = (y * width + x) * 4;
      const contrast = data[offset + 3] < 180
        ? 0
        : bgLuma - luminance(data[offset], data[offset + 1], data[offset + 2]);

      if (contrast < contrastThreshold) {
        y++;
        continue;
      }

      const start = y;
      let weightedY = 0;
      let totalWeight = 0;
      while (y < height) {
        const curOffset = (y * width + x) * 4;
        const curContrast = data[curOffset + 3] < 180
          ? 0
          : bgLuma - luminance(data[curOffset], data[curOffset + 1], data[curOffset + 2]);
        if (curContrast < contrastThreshold) break;
        weightedY += ((height - 1) - y) * curContrast;
        totalWeight += curContrast;
        y++;
      }

      const span = y - start;
      if (span <= maxBarHeight && totalWeight > 0) {
        runs.push({ center: weightedY / totalWeight, weight: totalWeight });
      }
    }

    if (!runs.length) continue;

    let chosen = runs[0];
    if (runs.length > 1) {
      let bestScore = -Infinity;
      for (const run of runs) {
        const proximity = prevY === undefined
          ? 0
          : -Math.abs(run.center - prevY) * 1.5;
        const score = run.weight + proximity;
        if (score > bestScore) {
          bestScore = score;
          chosen = run;
        }
      }
    }

    columns[x] = chosen.center;
    prevY = chosen.center;
    if (firstX === -1) firstX = x;
    lastX = x;
    found++;
  }

  const activeWidth = lastX - firstX + 1;
  if (firstX === -1 || activeWidth < Math.max(20, sampleCount * 0.4) || found < activeWidth * 0.5) {
    throw new Error(unreadable);
  }

  // Fill any small internal gaps linearly across [firstX, lastX]
  const trace: number[] = [];
  let prevIdx = -1;
  for (let x = firstX; x <= lastX; x++) {
    const val = columns[x];
    if (val === undefined) continue;
    const localIdx = x - firstX;
    if (prevIdx === -1) {
      for (let i = 0; i <= localIdx; i++) trace[i] = val;
    } else {
      const prevVal = trace[prevIdx];
      for (let i = prevIdx + 1; i <= localIdx; i++) {
        trace[i] = prevVal + ((val - prevVal) * (i - prevIdx)) / (localIdx - prevIdx);
      }
    }
    prevIdx = localIdx;
  }

  const minimum = Math.min(...trace);
  const range = Math.max(...trace) - minimum;
  if (range < Math.max(6, height * 0.04)) throw new Error(unreadable);

  // Sample real elapsed time, then zero-pad the single beat as in the training data.
  const beat = Array<number>(beatLength).fill(0);
  const traceLen = trace.length;
  for (let index = 0; index < sampleCount; index++) {
    const position = (index * (traceLen - 1)) / (duration * sampleRate);
    const left = Math.floor(position);
    const right = Math.min(traceLen - 1, Math.ceil(position));
    const amplitude = trace[left] + (trace[right] - trace[left]) * (position - left);
    beat[index] = (amplitude - minimum) / range;
  }
  return beat;
}

export async function readImageBeat(file: File, duration: number): Promise<number[]> {
  if (file.type !== "image/png" && file.type !== "image/jpeg") throw new Error("Choose a PNG or JPEG image.");
  if (file.size > 4 * 1024 * 1024) throw new Error("Choose an image no larger than 4 MiB.");
  const bitmap = await createImageBitmap(file).catch(() => {
    throw new Error("Couldn’t open this image. Try another PNG or JPEG.");
  });
  try {
    const scale = Math.min(1, 1200 / bitmap.width, 480 / bitmap.height);
    const canvas = document.createElement("canvas");
    canvas.width = Math.max(1, Math.round(bitmap.width * scale));
    canvas.height = Math.max(1, Math.round(bitmap.height * scale));
    const context = canvas.getContext("2d");
    if (!context) throw new Error("This browser couldn’t read the image.");
    context.fillStyle = "#fff";
    context.fillRect(0, 0, canvas.width, canvas.height);
    context.drawImage(bitmap, 0, 0, canvas.width, canvas.height);
    return extractImageBeat(context.getImageData(0, 0, canvas.width, canvas.height), duration);
  } finally {
    bitmap.close();
  }
}

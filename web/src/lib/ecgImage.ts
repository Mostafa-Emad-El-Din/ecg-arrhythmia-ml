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

export function extractImageBeat(image: ImageData, duration: number, rotationDegrees = 0): number[] {
  if (!Number.isFinite(duration) || duration < minStripSeconds || duration > maxStripSeconds) {
    throw new Error("Enter a duration between 0.2 and 1.496 seconds.");
  }

  if (!Number.isFinite(rotationDegrees) || Math.abs(rotationDegrees) > 30) {
    throw new Error("Rotation must be between -30 and 30 degrees.");
  }

  const { width, height } = image;
  let data = image.data;

  if (rotationDegrees !== 0) {
    const corrected = new Uint8ClampedArray(data.length);
    corrected.fill(255);

    const angle = (rotationDegrees * Math.PI) / 180;
    const cos = Math.cos(angle);
    const sin = Math.sin(angle);
    const cx = width / 2;
    const cy = height / 2;

    for (let y = 0; y < height; y++) {
      for (let x = 0; x < width; x++) {
        const dx = x - cx;
        const dy = y - cy;
        const sx = Math.round(cx + dx * cos - dy * sin);
        const sy = Math.round(cy + dx * sin + dy * cos);

        if (sx >= 0 && sx < width && sy >= 0 && sy < height) {
          const src = (sy * width + sx) * 4;
          const dst = (y * width + x) * 4;
          corrected.set(data.subarray(src, src + 4), dst);
        }
      }
    }
    data = corrected;
  }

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
    const localLumas: number[] = [];
    for (let yy = 0; yy < height; yy++) {
      const o = (yy * width + x) * 4;
      if (data[o + 3] >= 180) {
        localLumas.push(luminance(data[o], data[o + 1], data[o + 2]));
      }
    }
    localLumas.sort((a, b) => a - b);
    const localBg = localLumas.length
      ? localLumas[Math.floor(localLumas.length * 0.9)]
      : bgLuma;

    const runs: Run[] = [];
    let y = 0;

    while (y < height) {
      const offset = (y * width + x) * 4;
      const contrast = data[offset + 3] < 180
        ? 0
        : localBg - luminance(data[offset], data[offset + 1], data[offset + 2]);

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
          : localBg - luminance(data[curOffset], data[curOffset + 1], data[curOffset + 2]);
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

export async function readImageBeat(file: File, duration: number, rotationDegrees = 0): Promise<number[]> {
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
    return extractImageBeat(context.getImageData(0, 0, canvas.width, canvas.height), duration, rotationDegrees);
  } finally {
    bitmap.close();
  }
}

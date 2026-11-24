import { beatLength, sampleRate } from "./ecg";

export const minStripSeconds = 0.2;
export const maxStripSeconds = beatLength / sampleRate;

export function extractImageBeat(image: ImageData, duration: number): number[] {
  if (!Number.isFinite(duration) || duration < minStripSeconds || duration > maxStripSeconds) {
    throw new Error("Enter a duration between 0.2 and 1.496 seconds.");
  }

  const { data, width, height } = image;
  const sampleCount = Math.round(duration * sampleRate);
  if (width < sampleCount || height < 24) {
    throw new Error("Use a larger crop with a clear ECG trace.");
  }

  const trace: number[] = [];
  const maxGap = Math.max(2, Math.floor(width * 0.03));
  const maxSeparation = Math.max(3, Math.floor(height * 0.02));
  const unreadable = "Couldn’t follow one ECG trace. Crop a single dark beat on a light background.";
  let previous = -1;
  let found = 0;

  for (let x = 0; x < width; x++) {
    let top = -1;
    let bottom = -1;
    let split = false;
    for (let y = 0; y < height; y++) {
      const offset = (y * width + x) * 4;
      const high = Math.max(data[offset], data[offset + 1], data[offset + 2]);
      const low = Math.min(data[offset], data[offset + 1], data[offset + 2]);
      if (data[offset + 3] < 220 || high > 150 || high - low > 35) continue;
      if (top === -1) top = y;
      if (bottom !== -1 && y - bottom > maxSeparation) split = true;
      bottom = y;
    }
    if (top === -1 || split) continue;
    const center = (height - 1) - (top + bottom) / 2;
    if (x - previous - 1 > maxGap) throw new Error(unreadable);
    for (let index = previous + 1; index < x; index++) {
      trace[index] = previous === -1
        ? center
        : trace[previous] + (center - trace[previous]) * (index - previous) / (x - previous);
    }
    trace[x] = center;
    previous = x;
    found++;
  }

  if (found < width * 0.9 || width - previous - 1 > maxGap) throw new Error(unreadable);
  while (trace.length < width) trace.push(trace[previous]);
  const minimum = Math.min(...trace);
  const range = Math.max(...trace) - minimum;
  if (range < Math.max(6, height * 0.04)) throw new Error(unreadable);

  // Sample real elapsed time, then zero-pad the single beat as in the training data.
  const beat = Array<number>(beatLength).fill(0);
  for (let index = 0; index < sampleCount; index++) {
    const position = index * (width - 1) / (duration * sampleRate);
    const left = Math.floor(position);
    const amplitude = trace[left] + (trace[Math.ceil(position)] - trace[left]) * (position - left);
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

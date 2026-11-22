import { copyFile, mkdir, readdir } from "node:fs/promises";

const distribution = new URL("../node_modules/onnxruntime-web/dist/", import.meta.url);
const destination = new URL("../public/runtime/", import.meta.url);
const resources = (await readdir(distribution)).filter((name) =>
  /^ort-wasm-simd-threaded\.(wasm|mjs)$/.test(name),
);
if (resources.length !== 2) throw new Error("ONNX Runtime WASM assets are missing.");
await mkdir(destination, { recursive: true });
await Promise.all(resources.map((name) =>
  copyFile(new URL(name, distribution), new URL(name, destination)),
));

# Existing Next.js and FastAPI workflows

For the browser-only dashboard, use Node.js 22 or newer. Run `npm ci` and `npm run dev` inside `web/`, then open the local address. The browser uses the committed ONNX files, reports, and samples under `web/public/`. A Vercel deployment uses `web` as the root directory.

For the original Python training, export, and service commands, install `requirements-legacy.txt` under Python 3.12. Place the MIT-BIH train/test and PTBDB normal/abnormal CSVs in `data/raw/` for those commands.

```sh
python -m pip install -r requirements-legacy.txt
python -m src.train --full
python -m src.evaluate
python -m uvicorn backend.main:app --port 8000
```

Set `NEXT_PUBLIC_API_URL` in `web/.env.local` to connect the Next.js dashboard to the API. Enable authorized experiments with the server-only `RETRAIN_API_KEY`. If deployed separately, set the API's `ALLOWED_ORIGINS` to the HTTPS origin of the frontend. The API can also be built with `docker build -f backend/Dockerfile -t cardiotrace-api .`. Mount the legacy checkpoints and raw data at the matching paths for FastAPI features that need them.

The source-image analyzer accepts one cropped beat with a known crop duration. The [sample image](../web/public/samples/sample_ecg_strip.png) uses 0.416 seconds. The [original entry points and setup](https://github.com/Mostafa-Emad-El-Din/ecg-arrhythmia-ml/blob/7ad635f/README.md) describe the browser behavior in more detail.

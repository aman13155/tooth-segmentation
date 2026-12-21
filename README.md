# Tooth segmentation web app

## 1. Convert and add your model (fits in 512 MB)
Run `convert_to_tflite.py` in your Kaggle notebook, download `tooth_model.tflite` from the
Output panel and place it at `model/tooth_model.tflite`. Check the result looks right
locally before deploying.

To serve the original `.h5` instead, use `requirements-tf.txt`, set `MODEL_PATH` to the .h5,
and pick a 2 GB plan on Render.

If the file is over 100 MB, don't commit it to plain Git. Either use Git LFS, or host it
(Kaggle Dataset / Hugging Face) and set the `MODEL_URL` environment variable on Render.

## 2. (.h5 only) TensorFlow version
Match Kaggle: `import tensorflow as tf; print(tf.__version__)`, then set it in `requirements-tf.txt`.

## 3. Run locally
    python -m venv .venv && source .venv/bin/activate
    pip install -r requirements.txt
    python app.py     # http://localhost:5000

## 4. Deploy on Render
1. Push this folder to a GitHub repo.
2. Render dashboard: New > Blueprint (uses `render.yaml`), or New > Web Service with
   Build `pip install -r requirements.txt` and Start
   `gunicorn app:app --workers 1 --threads 2 --timeout 180`.
3. The Free plan (512 MB) works with the .tflite model. Free services sleep after 15 minutes idle
   and have 0.1 CPU, so the first request after a sleep is slow. Starter is also only 512 MB;
   for more memory choose the 1c-2g (Standard) plan.
4. Open the service URL. The first prediction is slow because the model loads then.

## Sample images (optional, recommended)
Run the "export samples" cell in Kaggle, download `samples.zip`, and unzip it into
`static/samples/` (files: `sample1.jpg`, `sample1_mask.png`, ...). The page then shows an
animated example and clickable samples. Check the dataset's license and that images are
anonymized before publishing them.

## Google features (all optional, switched on by environment variables)
| Feature | Needs | Variables |
|---|---|---|
| Google Translate switcher | nothing | none (always on; sends page text, never the X-ray, to Google) |
| Import from Google Drive | Google Cloud project: enable "Google Picker API" and "Google Drive API", create an OAuth Web client and an API key. Add your site URL under "Authorized JavaScript origins". Restrict the API key to your site URL. | `GOOGLE_CLIENT_ID`, `GOOGLE_API_KEY`, `GOOGLE_APP_ID` (the project number) |
| "Explain result" with Gemini | API key from Google AI Studio | `GEMINI_API_KEY` (optional `GEMINI_MODEL`, default `gemini-3.5-flash`) |

Gemini receives only two numbers (teeth coverage and region count), never the image. Keep API keys in Render's
Environment tab, never in the repo.

## Hosting on Google Cloud Run (alternative to Render, allows more memory)
    gcloud run deploy tooth-seg --source . --region asia-south1 --memory 2Gi --allow-unauthenticated
Uses the included `Dockerfile`. Set the same environment variables with `--set-env-vars`.
Training stays in Kaggle; Colab is only needed if you want to retrain somewhere else.

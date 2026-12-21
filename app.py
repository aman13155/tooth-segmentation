import base64, io, json, os, threading, urllib.request, urllib.error

import cv2
import numpy as np
from flask import Flask, jsonify, render_template, request

# Pin the model path/URL with environment variables on Render.
MODEL_PATH = os.environ.get("MODEL_PATH", "model/tooth_model.tflite")
MODEL_URL = os.environ.get("MODEL_URL")  # optional: direct download link
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY")
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash")
SIZE = 224
MAX_BYTES = 15 * 1024 * 1024

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_BYTES

_model = None
_lock = threading.Lock()


def get_model():
    """Return a callable: float32 array (1,224,224,1) -> predictions.
    Loads once, on first request. .tflite uses the small LiteRT runtime
    (fits in 512 MB); .h5/.keras uses full TensorFlow (needs ~2 GB)."""
    global _model
    with _lock:
        if _model is None:
            if not os.path.exists(MODEL_PATH):
                if not MODEL_URL:
                    raise FileNotFoundError(
                        f"Model not found at {MODEL_PATH}. Add the file or set MODEL_URL."
                    )
                os.makedirs(os.path.dirname(MODEL_PATH) or ".", exist_ok=True)
                urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)

            if MODEL_PATH.endswith(".tflite"):
                from ai_edge_litert.interpreter import Interpreter
                it = Interpreter(model_path=MODEL_PATH)
                it.allocate_tensors()
                i_idx = it.get_input_details()[0]["index"]
                o_idx = it.get_output_details()[0]["index"]
                run_lock = threading.Lock()  # interpreters aren't thread-safe

                def run(x):
                    with run_lock:
                        it.set_tensor(i_idx, x)
                        it.invoke()
                        return it.get_tensor(o_idx).copy()

                _model = run
            else:
                import tensorflow as tf
                keras_model = tf.keras.models.load_model(MODEL_PATH, compile=False)
                _model = lambda x: keras_model.predict(x, verbose=0)
        return _model


def to_data_url(img_bgr):
    ok, buf = cv2.imencode(".png", img_bgr)
    return "data:image/png;base64," + base64.b64encode(buf).decode()


@app.get("/")
def index():
    return render_template("index.html")


@app.get("/config")
def config():
    """Public settings the page needs. Never put secret keys here."""
    return jsonify(
        clientId=os.environ.get("GOOGLE_CLIENT_ID", ""),
        apiKey=os.environ.get("GOOGLE_API_KEY", ""),
        appId=os.environ.get("GOOGLE_APP_ID", ""),
        gemini=bool(GEMINI_API_KEY),
    )


@app.get("/samples")
def samples():
    """Lists sample X-rays (sampleN.jpg + sampleN_mask.png) in static/samples."""
    d = os.path.join(app.static_folder, "samples")
    out = []
    if os.path.isdir(d):
        for f in sorted(os.listdir(d)):
            if f.startswith("sample") and f.endswith(".jpg"):
                m = f[:-4] + "_mask.png"
                if os.path.exists(os.path.join(d, m)):
                    out.append({"img": f"/static/samples/{f}", "mask": f"/static/samples/{m}"})
    return jsonify(out)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict():
    file = request.files.get("image")
    if file is None:
        return jsonify(error="No image was uploaded."), 400

    data = np.frombuffer(file.read(), np.uint8)
    gray = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)
    if gray is None:
        return jsonify(error="That file isn't a readable image. Use PNG or JPG."), 400

    try:
        model = get_model()
    except Exception as e:
        return jsonify(error=f"Model unavailable: {e}"), 503

    h, w = gray.shape
    # Same preprocessing as training: grayscale, /255, resize to 224x224.
    x = cv2.resize(gray, (SIZE, SIZE)).astype("float32") / 255.0
    pred = model(x[None, ..., None])[0, ..., 0]

    # Back to the original size, then binarize at 0.5 like the notebook.
    mask = (cv2.resize(pred, (w, h), interpolation=cv2.INTER_LINEAR) >= 0.5).astype("uint8")

    base = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    tint = np.zeros_like(base)
    tint[mask == 1] = (50, 176, 255)  # BGR: amber
    overlay = np.where(mask[..., None] == 1, cv2.addWeighted(base, 0.55, tint, 0.45, 0), base)

    coverage = round(float(mask.mean()) * 100, 1)
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    min_area = 0.0002 * h * w  # ignore specks
    regions = int(sum(1 for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= min_area))
    return jsonify(
        original=to_data_url(base),
        mask=to_data_url(mask * 255),
        overlay=to_data_url(overlay),
        coverage=coverage,
        regions=regions,
    )


@app.post("/explain")
def explain():
    """Plain-language summary of the numbers only. The X-ray is never sent to Google."""
    if not GEMINI_API_KEY:
        return jsonify(error="AI summary is not configured."), 503
    body = request.get_json(silent=True) or {}
    try:
        coverage = float(body["coverage"])
        regions = int(body["regions"])
    except (KeyError, TypeError, ValueError):
        return jsonify(error="Missing result numbers."), 400
    lang = str(body.get("lang", "English"))[:30]
    prompt = (
        "A tooth-segmentation model analysed an adult panoramic dental X-ray. "
        f"It marked {coverage}% of the image as teeth, in {regions} separate regions "
        "(touching teeth can merge into one region, so this is not an exact tooth count). "
        f"Write 2 or 3 short plain sentences in {lang} explaining what these numbers mean. "
        "Do not diagnose, do not recommend treatment, and end by saying a dentist must review the X-ray."
    )
    payload = json.dumps({"contents": [{"parts": [{"text": prompt}]}]}).encode()
    req = urllib.request.Request(
        f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_MODEL}:generateContent",
        data=payload,
        headers={"Content-Type": "application/json", "x-goog-api-key": GEMINI_API_KEY},
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            data = json.load(r)
        text = data["candidates"][0]["content"]["parts"][0]["text"].strip()
    except Exception:
        return jsonify(error="The AI summary is unavailable right now."), 502
    return jsonify(text=text)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)), debug=True)

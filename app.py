import os
import io
import numpy as np
import onnxruntime as ort
from PIL import Image
from flask import Flask, request, jsonify, render_template

app = Flask(__name__)

# ── Model Setup ──────────────────────────────────────────────────────────────
MODEL_PATH = os.path.join(os.path.dirname(__file__), "deepfake_detector_resnet18.onnx")
session = ort.InferenceSession(MODEL_PATH, providers=["CPUExecutionProvider"])
INPUT_NAME = session.get_inputs()[0].name

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
CLASS_NAMES = ["Fake", "Real"]


def preprocess_image(image_bytes: bytes) -> np.ndarray:
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    image = image.resize((224, 224), Image.BILINEAR)
    arr = np.asarray(image, dtype=np.float32) / 255.0
    arr = (arr - MEAN) / STD
    arr = np.transpose(arr, (2, 0, 1))  # HWC -> CHW
    return np.expand_dims(arr, axis=0)


def softmax(logits: np.ndarray) -> np.ndarray:
    exp_logits = np.exp(logits - np.max(logits))
    return exp_logits / np.sum(exp_logits)


# ── Routes ───────────────────────────────────────────────────────────────────
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    if "image" not in request.files:
        return jsonify({"error": "No image uploaded"}), 400

    file = request.files["image"]
    if file.filename == "":
        return jsonify({"error": "Empty filename"}), 400

    try:
        tensor = preprocess_image(file.read())
        logits = session.run(None, {INPUT_NAME: tensor})[0][0]
        probabilities = softmax(logits)
        predicted_idx = int(np.argmax(probabilities))

        result = {
            "prediction": CLASS_NAMES[predicted_idx],
            "confidence": round(float(probabilities[predicted_idx]) * 100, 2),
            "probabilities": {
                "Fake": round(float(probabilities[0]) * 100, 2),
                "Real": round(float(probabilities[1]) * 100, 2),
            },
        }
        return jsonify(result)

    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    print("✅ ONNX model loaded")
    print("🚀 Starting Deepfake Detector at http://127.0.0.1:5000")
    app.run(debug=True, host="127.0.0.1", port=5000)

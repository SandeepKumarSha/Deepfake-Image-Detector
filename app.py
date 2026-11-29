import os
import io
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
from flask import Flask, request, jsonify, render_template

app = Flask(__name__)

# ── Model Setup ──────────────────────────────────────────────────────────────
MODEL_PATH = os.path.join(os.path.dirname(__file__), "deepfake_detector_resnet18.pth")
DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

# Build the same ResNet-18 architecture used during training
model = models.resnet18(weights=None)
model.fc = nn.Sequential(
    nn.Linear(512, 256),
    nn.ReLU(),
    nn.Dropout(0.5),
    nn.Linear(256, 2),
)  # 2 classes: real / fake

# Load trained weights
checkpoint = torch.load(MODEL_PATH, map_location=DEVICE, weights_only=True)
# Handle both raw state_dict and wrapped checkpoint formats
if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
    model.load_state_dict(checkpoint["state_dict"])
elif isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
    model.load_state_dict(checkpoint["model_state_dict"])
else:
    model.load_state_dict(checkpoint)

model.to(DEVICE)
model.eval()

# Same transforms used during training / evaluation
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])

CLASS_NAMES = ["Fake", "Real"]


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
        image = Image.open(io.BytesIO(file.read())).convert("RGB")
        tensor = transform(image).unsqueeze(0).to(DEVICE)

        with torch.no_grad():
            outputs = model(tensor)
            probabilities = torch.softmax(outputs, dim=1)[0]
            predicted_idx = torch.argmax(probabilities).item()

        result = {
            "prediction": CLASS_NAMES[predicted_idx],
            "confidence": round(probabilities[predicted_idx].item() * 100, 2),
            "probabilities": {
                "Fake": round(probabilities[0].item() * 100, 2),
                "Real": round(probabilities[1].item() * 100, 2),
            },
        }
        return jsonify(result)

    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    print(f"✅ Model loaded on {DEVICE}")
    print("🚀 Starting Deepfake Detector at http://127.0.0.1:5000")
    app.run(debug=True, host="127.0.0.1", port=5000)

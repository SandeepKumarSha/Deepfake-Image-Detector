# 🔍 Deepfake Image Detector

A deep learning-based web application that detects whether an image is **Real** or **AI-generated (Fake)** using a fine-tuned ResNet-18 CNN classifier.

![Evaluation Metrics](evaluation_metrics.png)

## 🚀 Features

- **Transfer Learning** — Fine-tuned ResNet-18 pretrained on ImageNet
- **Web Interface** — Clean drag-and-drop UI built with Flask
- **Real-time Prediction** — Upload an image and get instant classification with confidence scores
- **Class-balanced Training** — Weighted loss function to handle dataset imbalance

## 📊 Model Performance

- **Architecture:** ResNet-18 (pretrained on ImageNet)
- **Test Accuracy:** ~83%
- **Classes:** Fake (AI-generated) | Real (Authentic)

## 🛠️ Setup & Installation

```bash
# Clone the repository
git clone https://github.com/SandeepKumarSha/Deepfake-Image-Detector.git
cd Deepfake-Image-Detector

# Create virtual environment
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

## ▶️ Run the App

```bash
python3 app.py
```

Open [http://127.0.0.1:5000](http://127.0.0.1:5000) in your browser.

## 📁 Project Structure

```
├── app.py                          # Flask backend (model loading + prediction API)
├── train.py                        # Training script (ResNet-18 fine-tuning)
├── deepfake_detector_resnet18.pth  # Trained model weights
├── evaluation_metrics.png          # Training evaluation metrics
├── requirements.txt                # Python dependencies
└── templates/
    └── index.html                  # Frontend UI
```

## 🧠 How It Works

1. **Image Upload** — User uploads an image via the web interface
2. **Preprocessing** — Image is resized to 224×224 and normalized
3. **Inference** — ResNet-18 model classifies the image as Real or Fake
4. **Result** — Prediction and confidence scores are displayed with probability bars

## 🔧 Tech Stack

- **Backend:** Python, Flask, PyTorch
- **Frontend:** HTML, CSS, JavaScript
- **Model:** ResNet-18 (torchvision)
- **GPU Support:** Apple MPS / CUDA / CPU

## 📝 License

This project is for educational purposes.

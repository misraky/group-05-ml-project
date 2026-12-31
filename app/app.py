import base64
import io
import json
import time
from pathlib import Path

from flask import Flask, jsonify, render_template, request, send_from_directory
import joblib
import numpy as np
from PIL import Image, UnidentifiedImageError
import torch
import torch.nn as nn
from torchvision import models, transforms

APP_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = APP_DIR.parent
MODEL_DIR = PROJECT_ROOT / "model"
SAMPLE_DIR = APP_DIR / "sample_leaves"

ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
MAX_FILE_SIZE_BYTES = 10 * 1024 * 1024  # 10 MB
LOW_CONFIDENCE_THRESHOLD = 0.75
HIGH_ENTROPY_THRESHOLD = 0.45
MIN_FOLIAGE_RATIO = 0.22

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_FILE_SIZE_BYTES


def build_mobilenet_v2(num_classes: int) -> nn.Module:
    """Reconstruct the MobileNetV2 architecture matching training in experiment.ipynb."""
    model = models.mobilenet_v2(weights=None)
    model.classifier = nn.Sequential(
        nn.Dropout(0.3),
        nn.Linear(model.last_channel, 128),
        nn.ReLU(inplace=True),
        nn.Dropout(0.2),
        nn.Linear(128, num_classes),
    )
    return model


class CompactLeafCNN(nn.Module):
    """Reconstruct the Compact Custom CNN architecture matching experiment.ipynb."""

    def __init__(self, num_classes: int = 4):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.35),
            nn.Linear(128, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(0.25),
            nn.Linear(64, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


def extract_classical_features_pil(pil_img: Image.Image) -> np.ndarray:
    """Extract the 887-dim hybrid color, texture, and spatial feature vector."""
    rgb_64 = np.asarray(pil_img.convert("RGB").resize((64, 64), Image.BILINEAR), dtype=np.float32) / 255.0
    hsv_64 = np.asarray(pil_img.convert("HSV").resize((64, 64), Image.BILINEAR), dtype=np.float32) / 255.0
    rgb_16 = np.asarray(pil_img.convert("RGB").resize((16, 16), Image.BILINEAR), dtype=np.float32) / 255.0

    feats = []
    for arr in (rgb_64, hsv_64):
        for ch in range(3):
            hist, _ = np.histogram(arr[:, :, ch], bins=16, range=(0.0, 1.0))
            hist = hist.astype(np.float32) / (hist.sum() + 1e-8)
            feats.append(hist)
        feats.append(arr.mean(axis=(0, 1)))
        feats.append(arr.std(axis=(0, 1)))

    gray = 0.299 * rgb_64[:, :, 0] + 0.587 * rgb_64[:, :, 1] + 0.114 * rgb_64[:, :, 2]
    gx = np.diff(gray, axis=1, prepend=gray[:, :1])
    gy = np.diff(gray, axis=0, prepend=gray[:1, :])
    grad_mag = np.sqrt(gx ** 2 + gy ** 2)
    grad_hist, _ = np.histogram(np.clip(grad_mag, 0.0, 1.0), bins=8, range=(0.0, 1.0))
    grad_hist = grad_hist.astype(np.float32) / (grad_hist.sum() + 1e-8)
    lap = (
        -4 * gray
        + np.roll(gray, 1, axis=0) + np.roll(gray, -1, axis=0)
        + np.roll(gray, 1, axis=1) + np.roll(gray, -1, axis=1)
    )
    feats.append(grad_hist)
    feats.append(np.array([grad_mag.mean(), grad_mag.std(), lap.var()], dtype=np.float32))
    feats.append(rgb_16.flatten())
    return np.concatenate(feats)


def load_artifacts():
    meta_path = MODEL_DIR / "model_metadata.json"
    if not meta_path.exists():
        raise FileNotFoundError(
            f"Model metadata not found at {meta_path}. Run notebooks/experiment.ipynb first."
        )

    with open(meta_path, "r", encoding="utf-8") as f:
        metadata = json.load(f)

    model_file = metadata.get("model_file", "best_model.pth")
    model_path = MODEL_DIR / model_file
    if not model_path.exists():
        raise FileNotFoundError(
            f"Trained model not found at {model_path}. Run notebooks/experiment.ipynb first."
        )

    class_names = metadata["class_names"]

    if model_file.endswith(".pth"):
        ckpt = torch.load(model_path, map_location="cpu", weights_only=True)
        class_names = ckpt["class_names"]
        img_size = int(ckpt.get("img_size", 224))
        mean = ckpt.get("mean", [0.485, 0.456, 0.406])
        std = ckpt.get("std", [0.229, 0.224, 0.225])
        arch = ckpt.get("architecture", "mobilenet_v2")
        if arch == "mobilenet_v2":
            model = build_mobilenet_v2(num_classes=len(class_names))
        else:
            model = CompactLeafCNN(num_classes=len(class_names))
        model.load_state_dict(ckpt["model_state_dict"])
        model.eval()
        preprocess = transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ])
        return {"kind": "pytorch", "model": model, "class_names": class_names, "preprocess": preprocess, "metadata": metadata}

    pipe = joblib.load(model_path)
    return {"kind": "sklearn", "model": pipe, "class_names": class_names, "preprocess": None, "metadata": metadata}


ARTIFACTS = load_artifacts()
METADATA = ARTIFACTS["metadata"]
CLASS_NAMES = ARTIFACTS["class_names"]


def assess_prediction_warnings(rgb_img: Image.Image, probs: np.ndarray) -> dict:
    """Flag low-confidence predictions or images lacking plant-like foliage colors (non-blocking)."""
    hsv_arr = np.asarray(rgb_img.convert("HSV").resize((128, 128), Image.BILINEAR))
    h_deg = hsv_arr[:, :, 0] * (360.0 / 255.0)
    sat = hsv_arr[:, :, 1] / 255.0
    val = hsv_arr[:, :, 2] / 255.0
    # Cover healthy greens through yellow-green/tan/rust lesions while excluding neutral grays, whites, and blues/reds.
    foliage_mask = (h_deg >= 18.0) & (h_deg <= 170.0) & (sat >= 0.12) & (val >= 0.10) & (val <= 0.96)
    foliage_ratio = float(foliage_mask.mean())

    confidence = float(probs.max())
    norm_entropy = float(-np.sum(probs * np.log(probs + 1e-12)) / np.log(len(probs)))

    warnings = []
    if foliage_ratio < MIN_FOLIAGE_RATIO:
        warnings.append(
            f"Low foliage color detected ({foliage_ratio * 100.0:.1f}% plant-like pixels): "
            "this image may not contain a maize leaf. Because the model always chooses among 4 maize classes, "
            "please verify the input photo."
        )
    if confidence < LOW_CONFIDENCE_THRESHOLD or norm_entropy > HIGH_ENTROPY_THRESHOLD:
        warnings.append(
            f"Uncertain prediction ({confidence * 100.0:.1f}% confidence): probabilities are spread across classes, "
            "which commonly happens with blurry, off-target, or non-leaf images."
        )

    return {
        "warnings": warnings,
        "foliage_ratio_pct": round(foliage_ratio * 100.0, 1),
    }


def run_inference(pil_image: Image.Image) -> dict:
    """Run genuine trained model inference on a validated PIL RGB image."""
    rgb_img = pil_image.convert("RGB")
    t0 = time.perf_counter()

    if ARTIFACTS["kind"] == "pytorch":
        tensor_in = ARTIFACTS["preprocess"](rgb_img).unsqueeze(0)
        with torch.no_grad():
            logits = ARTIFACTS["model"](tensor_in)
            probs = torch.softmax(logits, dim=1)[0].numpy()
    else:
        feat_vec = extract_classical_features_pil(rgb_img).reshape(1, -1)
        probs = ARTIFACTS["model"].predict_proba(feat_vec)[0]

    inference_ms = (time.perf_counter() - t0) * 1000.0
    pred_idx = int(probs.argmax())
    pred_class = CLASS_NAMES[pred_idx]
    confidence = float(probs[pred_idx])
    guard = assess_prediction_warnings(rgb_img, probs)

    ranked_probs = sorted(
        [
            {"class_name": CLASS_NAMES[i], "probability": round(float(probs[i]) * 100.0, 2)}
            for i in range(len(CLASS_NAMES))
        ],
        key=lambda x: x["probability"],
        reverse=True,
    )

    preview_img = rgb_img.copy()
    preview_img.thumbnail((512, 512))
    buf = io.BytesIO()
    preview_img.save(buf, format="JPEG", quality=90)
    b64_img = base64.b64encode(buf.getvalue()).decode("ascii")

    class_info = METADATA.get("class_info", {}).get(pred_class, {})
    return {
        "predicted_class": pred_class,
        "confidence_pct": round(confidence * 100.0, 2),
        "probabilities": ranked_probs,
        "class_info": class_info,
        "inference_ms": round(inference_ms, 2),
        "warnings": guard["warnings"],
        "foliage_ratio_pct": guard["foliage_ratio_pct"],
        "image_data_url": f"data:image/jpeg;base64,{b64_img}",
    }


def list_sample_leaves():
    if not SAMPLE_DIR.exists():
        return []
    items = []
    for p in sorted(SAMPLE_DIR.iterdir()):
        if p.is_file() and p.suffix.lower() in ALLOWED_EXTENSIONS:
            label = p.stem.replace("_", " ").title()
            items.append({"filename": p.name, "label": label})
    return items


@app.route("/", methods=["GET"])
def index():
    return render_template("index.html", metadata=METADATA, samples=list_sample_leaves())


@app.route("/sample/<path:filename>", methods=["GET"])
def serve_sample(filename: str):
    if "/" in filename or "\\" in filename or ".." in filename:
        return jsonify({"error": "Invalid sample path."}), 400
    target = SAMPLE_DIR / filename
    if not target.exists():
        return jsonify({"error": "Sample image not found."}), 404
    return send_from_directory(SAMPLE_DIR, filename)


@app.route("/predict", methods=["POST"])
def predict():
    if "file" not in request.files:
        return jsonify({"error": "No image file provided. Please select a leaf image first."}), 400

    file = request.files["file"]
    if not file or not file.filename or file.filename.strip() == "":
        return jsonify({"error": "Empty file selection. Please choose a valid leaf image."}), 400

    ext = Path(file.filename).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        allowed_str = ", ".join(sorted(ALLOWED_EXTENSIONS))
        return jsonify({
            "error": f"Unsupported file type '{ext or 'unknown'}'. Allowed formats: {allowed_str}."
        }), 400

    raw_bytes = file.read()
    if not raw_bytes:
        return jsonify({"error": "Uploaded file is empty (0 bytes)."}), 400
    if len(raw_bytes) > MAX_FILE_SIZE_BYTES:
        return jsonify({"error": "File exceeds the 10 MB size limit."}), 400

    try:
        with Image.open(io.BytesIO(raw_bytes)) as im:
            im.verify()
        with Image.open(io.BytesIO(raw_bytes)) as im:
            im.load()
            result = run_inference(im)
    except (UnidentifiedImageError, OSError, ValueError):
        return jsonify({
            "error": "Could not decode image. The file may be corrupted or not a real image."
        }), 400

    result["filename"] = Path(file.filename).name
    return jsonify(result), 200


@app.route("/predict-sample", methods=["POST"])
def predict_sample():
    payload = request.get_json(silent=True) or {}
    filename = str(payload.get("filename", "")).strip()
    if not filename or "/" in filename or "\\" in filename or ".." in filename:
        return jsonify({"error": "Invalid sample filename."}), 400

    target = SAMPLE_DIR / filename
    if not target.exists():
        return jsonify({"error": f"Sample image '{filename}' does not exist."}), 404

    with Image.open(target) as im:
        result = run_inference(im)
    result["filename"] = filename
    return jsonify(result), 200


@app.route("/health", methods=["GET"])
def health():
    return jsonify({
        "status": "ok",
        "selected_model": METADATA.get("selected_model"),
        "model_file": METADATA.get("model_file"),
        "classes": CLASS_NAMES,
    }), 200


@app.errorhandler(413)
def file_too_large(_err):
    return jsonify({"error": "Uploaded file is too large (maximum 10 MB)."}), 413


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)

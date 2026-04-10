import io
import os
from pathlib import Path

import numpy as np
from dotenv import load_dotenv
from flask import Flask, jsonify, request, send_file
from PIL import Image

load_dotenv()

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = int(os.getenv("MAX_UPLOAD_MB", "10")) * 1024 * 1024

API_KEY = os.getenv("APP_API_KEY")
MODEL_PATH = Path(os.getenv("MODEL_PATH", "artifacts/models/house_unet.pt"))
IMAGE_SIZE = int(os.getenv("IMAGE_SIZE", "256"))
MASK_THRESHOLD = float(os.getenv("MASK_THRESHOLD", "0.5"))

_model = None


def require_api_key():
    if not API_KEY:
        return None
    if request.headers.get("X-API-Key") != API_KEY:
        return jsonify({"error": "Missing or invalid API key"}), 401
    return None


def get_model():
    global _model
    if _model is None:
        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                f"Model checkpoint not found at {MODEL_PATH}. "
                "Run scripts/train_segmentation.py first or set MODEL_PATH."
            )
        from house_segmentation.model import load_model

        _model = load_model(MODEL_PATH)
    return _model


def predict_mask(image):
    import torch

    original_size = image.size
    resized = image.convert("RGB").resize((IMAGE_SIZE, IMAGE_SIZE))
    image_array = np.asarray(resized, dtype=np.float32) / 255.0
    tensor = torch.from_numpy(image_array.transpose(2, 0, 1)).unsqueeze(0)

    with torch.no_grad():
        logits = get_model()(tensor)
        probs = torch.sigmoid(logits)[0, 0].cpu().numpy()

    mask = (probs >= MASK_THRESHOLD).astype(np.uint8) * 255
    return Image.fromarray(mask, mode="L").resize(original_size, Image.Resampling.NEAREST)


@app.route("/", methods=["GET"])
def home():
    return jsonify(
        {
            "message": "House segmentation service is running",
            "endpoints": ["/health", "/predict"],
            "model_path": str(MODEL_PATH),
        }
    )


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "model_exists": MODEL_PATH.exists()}), 200


@app.route("/predict", methods=["POST"])
def predict():
    key_error = require_api_key()
    if key_error:
        return key_error

    uploaded = request.files.get("image")
    if uploaded is None:
        return jsonify({"error": "Upload an aerial image as multipart field 'image'."}), 400

    try:
        image = Image.open(uploaded.stream)
        mask = predict_mask(image)
        output = io.BytesIO()
        mask.save(output, format="PNG")
        output.seek(0)
        return send_file(output, mimetype="image/png", download_name="house_mask.png")
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.getenv("PORT", "5000")), debug=False)

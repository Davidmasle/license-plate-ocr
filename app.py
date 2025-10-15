from flask import Flask, request, jsonify
import tempfile
import os
from detector import PlateDetector
from ocr_engine import OCREngine
from utils import choose_best_plate
import cv2

MODEL_PATH = "LP-detection.pt"
detector = PlateDetector(MODEL_PATH)
ocr = OCREngine(use_gpu=False)

app = Flask(__name__)

@app.route("/detect", methods=["POST"])
def detect():
    if "image" not in request.files:
        return jsonify({"error": "no image file"}), 400
    f = request.files["image"]
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".jpg")
    f.save(tmp.name)
    img = cv2.imread(tmp.name)
    os.unlink(tmp.name)
    if img is None:
        return jsonify({"error": "invalid image"}), 400

    boxes = detector.detect(img, conf=0.25, iou=0.45)
    res = []
    for i, (x1, y1, x2, y2) in enumerate(boxes):
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(img.shape[1], x2), min(img.shape[0], y2)
        crop = img[y1:y2, x1:x2].copy()
        raw_text, conf_score, _ = ocr.ocr_on_variants(crop)
        plate = choose_best_plate(raw_text)
        res.append({
            "plate_text": plate,
            "raw_text": raw_text,
            "confidence": float(conf_score),
            "bbox": [int(x1), int(y1), int(x2), int(y2)]
        })
    return jsonify({"plates": res})

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)

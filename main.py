import os
import cv2
import json
import argparse
from detector import PlateDetector
from ocr_engine import OCREngine
from utils import choose_best_plate

def process_image(path, model_path, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    img = cv2.imread(path)
    if img is None:
        print("Не удалось открыть", path)
        return []

    detector = PlateDetector(model_path)
    ocr = OCREngine(use_gpu=False)

    boxes = detector.detect(img, conf=0.25, iou=0.45)
    results = []

    for i, (x1, y1, x2, y2) in enumerate(boxes):
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(img.shape[1], x2), min(img.shape[0], y2)
        crop = img[y1:y2, x1:x2].copy()
        crop_path = os.path.join(out_dir, f"plate_{i}.jpg")
        cv2.imwrite(crop_path, crop)

        raw_text, conf, src = ocr.ocr_on_variants(crop)
        plate = choose_best_plate(raw_text)

        results.append({
            "plate_text": plate,
            "raw_text": raw_text,
            "confidence": float(conf),
            "bbox": [x1, y1, x2, y2],
            "crop_path": crop_path
        })

        cv2.rectangle(img, (x1, y1), (x2, y2), (0,255,0), 2)
        cv2.putText(img, plate, (x1, max(0, y1-10)), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,255,0), 2)

    out_img = os.path.join(out_dir, "annotated.jpg")
    cv2.imwrite(out_img, img)
    out_json = os.path.join(out_dir, "results.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print(f"[INFO] Сохранено {out_img}, {out_json}")
    return results

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, help="путь к .pt модели YOLO (детектор)")
    parser.add_argument("--input", required=True, help="изображение или папка")
    parser.add_argument("--out", default="results", help="папка для результатов")
    args = parser.parse_args()

    inputs = []
    if os.path.isdir(args.input):
        for fn in os.listdir(args.input):
            if fn.lower().endswith((".jpg",".png",".jpeg")):
                inputs.append(os.path.join(args.input, fn))
    else:
        inputs = [args.input]

    for p in inputs:
        print("Processing", p)
        process_image(p, args.model, args.out)

from ultralytics import YOLO
import cv2

class PlateDetector:
    def __init__(self, model_path):
        self.model = YOLO(model_path)

    def detect(self, image, conf=0.25, iou=0.45):
        results = self.model.predict(image, conf=conf, iou=iou, verbose=False)
        if not results or len(results[0].boxes) == 0:
            return []
        boxes = []
        for box in results[0].boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            boxes.append((x1, y1, x2, y2))
        return boxes

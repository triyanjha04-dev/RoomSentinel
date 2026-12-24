import torch
from ultralytics import YOLO


class PersonDetector:

    def __init__(
        self,
        model_path="yolo11n.pt",
        confidence=0.5,
        iou_threshold=0.45,
        image_size=640
    ):

        self.model = YOLO(model_path)

        self.confidence = confidence
        self.iou_threshold = iou_threshold
        self.image_size = image_size

        self.device = "cuda:0" if torch.cuda.is_available() else "cpu"

        print(f"Running detection on: {self.device}")

        if torch.cuda.is_available():
            print(f"GPU: {torch.cuda.get_device_name(0)}")

    def detect(self, frame):

        results = self.model.predict(
            source=frame,
            conf=self.confidence,
            iou=self.iou_threshold,
            imgsz=self.image_size,
            classes=[0],
            device=self.device,
            verbose=False
        )

        detections = []

        boxes = results[0].boxes.data.cpu().tolist()

        for box in boxes:

            x1, y1, x2, y2, confidence, class_id = box

            detection = {
                "bbox": (
                    int(x1),
                    int(y1),
                    int(x2),
                    int(y2)
                ),
                "confidence": float(confidence),
                "class_id": int(class_id)
            }

            detections.append(detection)

        return detections

from ultralytics import YOLO
from collections import defaultdict, deque
import numpy as np
import cv2
import time


class PersonTracker:

    def __init__(
        self,
        model_path="yolo11n.pt",
        confidence=0.1,
        imgsz=416,
        device=0,
        history_length=30
    ):

        self.model = YOLO(model_path)

        self.confidence = confidence
        self.imgsz = imgsz
        self.device = device

        # Store movement history for each person
        self.track_history = defaultdict(
            lambda: deque(maxlen=history_length)
        )

        # Store last observation time
        self.last_seen = {}

    def track(self, frame):

        results = self.model.track(
            source=frame,
            persist=True,
            tracker="bytetrack.yaml",
            classes=[0],
            conf=self.confidence,
            iou=0.45,
            imgsz=self.imgsz,
            device=self.device,
            verbose=False
        )

        boxes = results[0].boxes

        if boxes is None or boxes.id is None:
            return []

        # Extract tracking information
        coordinates = boxes.xyxy.cpu().numpy()
        confidences = boxes.conf.cpu().numpy()
        track_ids = boxes.id.int().cpu().tolist()

        tracks = []

        current_time = time.monotonic()

        for box, confidence, track_id in zip(
            coordinates, confidences, track_ids
        ):

            x1, y1, x2, y2 = map(int, box)

            center_x = (x1 + x2) // 2
            center_y = (y1 + y2) // 2

            center = (center_x, center_y)
            bottom_center = (center_x, y2)

            track = {
                "track_id": track_id,
                "bbox": (x1, y1, x2, y2),
                "confidence": float(confidence),
                "center": center,
                "bottom_center": bottom_center
            }

            tracks.append(track)

            # Update movement history
            self.track_history[track_id].append(center)

            # Update timestamp
            self.last_seen[track_id] = current_time

        return tracks

    def draw_trajectory(self, frame, track_id):

        history = self.track_history.get(track_id)

        if history is None or len(history) < 2:
            return frame

        points = np.array(history, dtype=np.int32)

        cv2.polylines(
            frame,
            [points],
            False,
            (0, 255, 255),
            2
        )

        return frame

    def cleanup(self, timeout=5):

        current_time = time.monotonic()

        expired_ids = []

        for track_id, timestamp in self.last_seen.items():

            elapsed_time = current_time - timestamp

            if elapsed_time > timeout:
                expired_ids.append(track_id)

        # Remove expired tracking information
        for track_id in expired_ids:

            self.track_history.pop(track_id, None)
            self.last_seen.pop(track_id, None)

        return expired_ids
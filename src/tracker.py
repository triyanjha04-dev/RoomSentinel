from collections import defaultdict, deque
from time import monotonic

import cv2
import numpy as np

from ultralytics import YOLO


class PersonTracker:

    def __init__(self, model_path="yolo11n.pt"):

        self.model = YOLO(model_path)

        self.track_history = defaultdict(
            lambda: deque(maxlen=30)
        )

   boxes = results[0].boxes

    if boxes.id is None:
        return []

    coordinates = boxes.xyxy.cpu().numpy()
    confidences = boxes.conf.cpu().numpy()
    track_ids = boxes.id.int().cpu().tolist()

    tracks = []

    for box, confidence, track_id in zip(
        coordinates, confidences, track_ids
    ):
        x1, y1, x2, y2 = map(int, box)

        center_x = (x1 + x2) // 2
        center_y = (y1 + y2) // 2

        track = {
            "track_id": track_id,
            "bbox": (x1, y1, x2, y2),
            "confidence": float(confidence),
            "center": (center_x, center_y)
        }

        tracks.append(track)

        self.track_history[track_id].append(
            (center_x, center_y)
        )

    return tracks
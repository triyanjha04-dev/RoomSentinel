import cv2 as cv


class ROIManager:

    def __init__(self):

        self.coordinates = None

    def select(self, frame):

        x, y, w, h = cv.selectROI(
            "Select Entrance",
            frame,
            showCrosshair=True,
            fromCenter=False
        )

        cv.destroyWindow("Select Entrance")

        if w == 0 or h == 0:
            raise ValueError("ROI selection cancelled")

        self.coordinates = (x, y, w, h)

        return self.coordinates

    def extract(self, frame):

        if self.coordinates is None:
            raise ValueError("ROI has not been selected")

        x, y, w, h = self.coordinates

        return frame[y:y+h, x:x+w].copy()

    def draw(self, frame):

        if self.coordinates is None:
            return frame

        x, y, w, h = self.coordinates

        cv.rectangle(
            frame,
            (x, y),
            (x + w - 1, y + h - 1),
            (0, 255, 0),
            2
        )

        cv.putText(
            frame,
            "Entrance",
            (x, max(y - 10, 25)),
            cv.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )
    def contains_point(self, point):

        if self.coordinates is None:
            raise ValueError("ROI has not been selected")

        x, y, w, h = self.coordinates

        px, py = point

        return (
            x <= px < x + w and
            y <= py < y + h
        )

           

        return frame
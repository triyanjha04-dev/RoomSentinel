import cv2 as cv


class Camera:

    def __init__(self, source=0, width=1280, height=720, fps=30):

        self.cap = cv.VideoCapture(source)

        if not self.cap.isOpened():
            self.cap.release()
            raise RuntimeError("Cannot open camera")

        self.cap.set(cv.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv.CAP_PROP_FRAME_HEIGHT, height)
        self.cap.set(cv.CAP_PROP_FPS, fps)

    def read(self):

        ret, frame = self.cap.read()

        if not ret:
            raise RuntimeError("Failed to capture frame")

        return frame

    def get_properties(self):

        return {
            "width": int(self.cap.get(cv.CAP_PROP_FRAME_WIDTH)),
            "height": int(self.cap.get(cv.CAP_PROP_FRAME_HEIGHT)),
            "fps": self.cap.get(cv.CAP_PROP_FPS)
        }

    def release(self):

        self.cap.release()
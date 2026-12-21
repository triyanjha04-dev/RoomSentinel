import cv2 as cv
import time

from src.camera import Camera
from src.roi import ROIManager
from src.detector import PersonDetector


def main():

    # Initialize components
    detector = PersonDetector()
    roi_manager = ROIManager()
    camera = Camera()

    # Colors in BGR format
    GREEN = (0, 255, 0)
    RED = (0, 0, 255)
    WHITE = (255, 255, 255)
    YELLOW = (0, 255, 255)

    font = cv.FONT_HERSHEY_SIMPLEX

    try:

        print("Camera properties:", camera.get_properties())

        # Select entrance ROI
        frame = camera.read()

        roi_manager.select(frame)

        # Warm up the model
        print("Warming up model...")
        detector.detect(frame)

        # Initialize FPS variables
        start_time = time.perf_counter()
        total_frames = 0
        fps = 0.0

        print("RoomSentinel started")

        while True:

            # Capture frame
            frame = camera.read()

            height, width = frame.shape[:2]

            # Measure detection time
            detection_start = time.perf_counter()

            detections = detector.detect(frame)

            detection_end = time.perf_counter()

            detection_time = (
                detection_end - detection_start
            ) * 1000

            # Initialize person counters
            total_people = len(detections)
            people_in_roi = 0

            # Draw entrance boundary
            roi_manager.draw(frame)

            # Process all detected people
            for detection in detections:

                x1, y1, x2, y2 = detection["bbox"]

                confidence = detection["confidence"]

                # Calculate bottom-center point
                center_x = (x1 + x2) // 2
                center_y = min(y2, height - 1)

                point = (center_x, center_y)

                # Check ROI membership
                inside = roi_manager.contains_point(point)

                if inside:
                    color = RED
                    people_in_roi += 1

                else:
                    color = GREEN

                # Draw person bounding box
                cv.rectangle(
                    frame,
                    (x1, y1),
                    (x2, y2),
                    color,
                    2
                )

                # Draw confidence score
                label = f"Person {confidence:.2f}"

                cv.putText(
                    frame,
                    label,
                    (x1, max(y1 - 10, 25)),
                    font,
                    0.6,
                    color,
                    2,
                    cv.LINE_AA
                )

                # Draw bottom-center point
                cv.circle(
                    frame,
                    point,
                    5,
                    YELLOW,
                    -1
                )

            # Calculate FPS
            total_frames += 1

            current_time = time.perf_counter()
            elapsed_time = current_time - start_time

            if elapsed_time >= 1.0:

                fps = total_frames / elapsed_time

                total_frames = 0
                start_time = current_time

            # Performance and detection information
            information = [
                f"FPS: {fps:.2f}",
                f"Detection: {detection_time:.2f} ms",
                f"People: {total_people}",
                f"People in ROI: {people_in_roi}",
                f"Resolution: {width}x{height}"
            ]

            for i, text in enumerate(information):

                cv.putText(
                    frame,
                    text,
                    (10, 30 + i * 30),
                    font,
                    0.7,
                    WHITE,
                    2,
                    cv.LINE_AA
                )

            # Display output
            cv.imshow("RoomSentinel", frame)

            # Exit on Q or Escape
            key = cv.waitKey(1) & 0xFF

            if key == ord("q") or key == 27:
                break

    finally:

        camera.release()
        cv.destroyAllWindows()

        print("RoomSentinel stopped")


if __name__ == "__main__":
    main()
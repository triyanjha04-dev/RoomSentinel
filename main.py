import cv2 as cv
import time
from src.camera import Camera
from src.roi import ROIManager


def main():

    camera = Camera()
    roi_manager = ROIManager()

    try:

        print("Camera properties:", camera.get_properties())

        frame = camera.read()

        roi_manager.select(frame)

        start_time = time.perf_counter()
        total_frames = 0
        fps = 0.0

        while True:

            frame = camera.read()

            height, width = frame.shape[:2]

            # Extract entrance region
            roi  =  roi_manager.extract(frame)

            # Calculate FPS
            total_frames += 1

            current_time = time.perf_counter()
            elapsed_time = current_time - start_time

            if elapsed_time >= 1.0:

                fps = total_frames / elapsed_time
                total_frames = 0
                start_time = current_time

            # Draw entrance boundary
            frame = roi_manager.draw(frame)

            # Display performance information
            text = f"FPS: {fps:.2f} | {width}x{height}"

            cv.putText(
                frame,
                text,
                (10, 30),
                cv.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2
            )

            cv.imshow("RoomSentinel", frame)

            key = cv.waitKey(1) & 0xFF

            if key == ord("q") or key == 27:
                break

    finally:

        camera.release()
        cv.destroyAllWindows()


if __name__ == "__main__":
    main()
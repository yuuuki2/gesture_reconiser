import time
import threading
from pathlib import Path

import cv2
import mediapipe as mp

BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

MODEL_PATH = Path(__file__).parent.parent / "models" / "hand_landmarker.task"

# Pairs of landmark indices that form the hand skeleton
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),          # thumb
    (0, 5), (5, 6), (6, 7), (7, 8),          # index finger
    (5, 9), (9, 10), (10, 11), (11, 12),     # middle finger
    (9, 13), (13, 14), (14, 15), (15, 16),   # ring finger
    (13, 17), (17, 18), (18, 19), (19, 20),  # pinky
    (0, 17),                                 # palm base
]

latest_result = None
lock = threading.Lock()


def on_result(result, output_image: mp.Image, timestamp_ms: int):
    global latest_result
    with lock:
        latest_result = result


options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=str(MODEL_PATH)),
    running_mode=VisionRunningMode.LIVE_STREAM,
    num_hands=2,
    result_callback=on_result,
)

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise RuntimeError("Webcam could not be opened")

start = time.monotonic()

with HandLandmarker.create_from_options(options) as landmarker:
    while True:
        ok, frame_bgr = cap.read()
        if not ok:
            break
        frame_bgr = cv2.flip(frame_bgr, 1)

        rgb_frame = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        timestamp_ms = int((time.monotonic() - start) * 1000)
        landmarker.detect_async(mp_image, timestamp_ms)

        with lock:
            result = latest_result
        if result:
            h, w = frame_bgr.shape[:2]
            for hand in result.hand_landmarks:
                points = [(int(lm.x * w), int(lm.y * h)) for lm in hand]

                for a, b in HAND_CONNECTIONS:
                    cv2.line(frame_bgr, points[a], points[b], (255, 255, 255), 2)

                for p in points:
                    cv2.circle(frame_bgr, p, 4, (0, 255, 0), -1)

            cv2.putText(frame_bgr, f"Hands: {len(result.hand_landmarks)}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        cv2.imshow("Gesture Recogniser", frame_bgr)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

cap.release()
cv2.destroyAllWindows()
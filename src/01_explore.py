import time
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


def print_result(result):
    """Struktur von result einmal ausgeben (Skriptum 2.2 / 2.3)."""
    print("\n===== Struktur von result =====")
    print("Anzahl Haende:", len(result.hand_landmarks))
    for i, hand in enumerate(result.hand_landmarks):
        side = result.handedness[i][0]
        print(f"Hand {i}: {side.category_name} (Score {side.score:.2f})")
        print(f"  Anzahl Landmarks: {len(hand)}")
        print(f"  Attribute pro Landmark: x, y, z")
        xs = [lm.x for lm in hand]
        ys = [lm.y for lm in hand]
        zs = [lm.z for lm in hand]
        print(f"  x: {min(xs):.3f} .. {max(xs):.3f}  (normalisiert auf Bildbreite)")
        print(f"  y: {min(ys):.3f} .. {max(ys):.3f}  (normalisiert auf Bildhoehe)")
        print(f"  z: {min(zs):+.3f} .. {max(zs):+.3f}  (relative Tiefe zum Handgelenk)")
        print(f"  Landmark 0 (Handgelenk): {hand[0]}")
    print("================================\n")


# VIDEO-Modus: synchron, Ergebnis kommt direkt zurueck -> Inferenzzeit messbar
options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=str(MODEL_PATH)),
    running_mode=VisionRunningMode.VIDEO,
    num_hands=2,
)

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise RuntimeError("Webcam could not be opened")

printed = False
prev_time = time.perf_counter()
fps = 0.0
infer_ms = 0.0

with HandLandmarker.create_from_options(options) as landmarker:
    while True:
        ok, frame_bgr = cap.read()
        if not ok:
            break

        # MediaPipe bekommt das ORIGINALBILD (nicht gespiegelt), in RGB
        rgb_frame = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

        # Inferenzzeit messen
        t0 = time.perf_counter()
        result = landmarker.detect_for_video(mp_image, int(time.monotonic() * 1000))
        infer_ms = (time.perf_counter() - t0) * 1000

        # FPS messen
        now = time.perf_counter()
        fps = 1.0 / (now - prev_time)
        prev_time = now

        # Struktur von result einmal ausgeben (Taste p: nochmal)
        if result.hand_landmarks and not printed:
            print_result(result)
            printed = True

        # NUR die Anzeige spiegeln
        display = cv2.flip(frame_bgr, 1)
        h, w = display.shape[:2]

        for i, hand in enumerate(result.hand_landmarks):
            # x mitspiegeln, damit die Punkte auf der gespiegelten Anzeige passen
            points = [(int((1 - lm.x) * w), int(lm.y * h)) for lm in hand]

            for a, b in HAND_CONNECTIONS:
                cv2.line(display, points[a], points[b], (255, 255, 255), 2)

            # Punkte mit Index beschriften
            for idx, p in enumerate(points):
                cv2.circle(display, p, 4, (0, 255, 0), -1)
                cv2.putText(display, str(idx), (p[0] + 6, p[1] - 6),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1)

            # Haendigkeit beim Handgelenk anzeigen
            side = result.handedness[i][0].category_name
            cv2.putText(display, side, (points[0][0] - 20, points[0][1] + 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)

        cv2.putText(display, f"Hands: {len(result.hand_landmarks)}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.putText(display, f"FPS: {fps:.1f}", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.putText(display, f"MediaPipe: {infer_ms:.1f} ms", (10, 90),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

        cv2.imshow("Gesture Recogniser", display)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("p"):
            print(f"FPS: {fps:.1f} | MediaPipe: {infer_ms:.1f} ms | Haende: {len(result.hand_landmarks)}")
            if result.hand_landmarks:
                print_result(result)

cap.release()
cv2.destroyAllWindows()

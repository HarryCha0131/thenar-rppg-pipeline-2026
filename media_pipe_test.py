"""Simple MediaPipe hand tracking with adjustable FPS."""

import time

import cv2
import mediapipe as mp

TARGET_FPS = 15.0
CAMERA_INDEX = 0
MAX_CAMERA_INDEX = 5


def list_available_cameras(max_index: int) -> list[int]:
    available = []
    for index in range(max_index + 1):
        cap = cv2.VideoCapture(index)
        if cap.isOpened():
            available.append(index)
        cap.release()
    return available


def main() -> None:
    available = list_available_cameras(MAX_CAMERA_INDEX)
    if available:
        print(f"Available cameras: {available}")
    else:
        print("Available cameras: none found")

    target_interval = 1.0 / max(TARGET_FPS, 1e-6)

    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        raise RuntimeError("Unable to open camera.")

    # Try to hint the camera FPS; not all drivers respect this.
    cap.set(cv2.CAP_PROP_FPS, TARGET_FPS)

    mp_hands = mp.solutions.hands
    mp_drawing = mp.solutions.drawing_utils
    mp_drawing_styles = mp.solutions.drawing_styles

    with mp_hands.Hands(
        model_complexity=0,
        max_num_hands=2,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    ) as hands:
        prev_time = 0.0
        while True:
            now = time.time()
            elapsed = now - prev_time
            if elapsed < target_interval:
                time.sleep(target_interval - elapsed)
            prev_time = time.time()

            success, frame = cap.read()
            if not success:
                break

            # Flip for a selfie-view display.
            frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            rgb.flags.writeable = False
            results = hands.process(rgb)
            rgb.flags.writeable = True

            if results.multi_hand_landmarks:
                for hand_landmarks in results.multi_hand_landmarks:
                    mp_drawing.draw_landmarks(
                        frame,
                        hand_landmarks,
                        mp_hands.HAND_CONNECTIONS,
                        mp_drawing_styles.get_default_hand_landmarks_style(),
                        mp_drawing_styles.get_default_hand_connections_style(),
                    )

            cv2.putText(
                frame,
                f"FPS target: {TARGET_FPS:.1f}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2,
            )

            cv2.imshow("MediaPipe Hands", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

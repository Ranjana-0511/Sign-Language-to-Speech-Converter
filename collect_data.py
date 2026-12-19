
import cv2
import mediapipe as mp
import csv
import time
from pathlib import Path
from utils import extract_landmarks

DATA_DIR = Path("dataset")
DATA_DIR.mkdir(exist_ok=True)

label = input("Enter sign label (A, B or C): ").strip().upper()

if label not in ["A", "B", "C"]:
    print("Invalid label. Please enter A, B or C.")
    raise SystemExit

file_path = DATA_DIR / f"{label}.csv"

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

camera = cv2.VideoCapture(0)

if not camera.isOpened():
    print("Camera not detected!")
    hands.close()
    raise SystemExit

MAX_SAMPLES = 100
sample_count = 0
last_save_time = 0
SAVE_INTERVAL = 0.25

print("\nShow the ISL sign for:", label)
print("Samples will be collected automatically.")
print("Press Q to stop collecting.\n")

try:
    with open(file_path, "a", newline="") as file:
        writer = csv.writer(file)

        while camera.isOpened() and sample_count < MAX_SAMPLES:
            success, frame = camera.read()

            if not success:
                print("Unable to read camera.")
                break

            frame = cv2.flip(frame, 1)
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = hands.process(rgb_frame)

            left_features = [0.0] * 63
            right_features = [0.0] * 63
            detected_hands = 0

            if results.multi_hand_landmarks:
                detected_hands = len(results.multi_hand_landmarks)

                for hand_landmarks, handedness in zip(
                    results.multi_hand_landmarks,
                    results.multi_handedness
                ):
                    hand_features = extract_landmarks(
                        hand_landmarks
                    ).tolist()

                    hand_label = handedness.classification[0].label

                    if hand_label == "Left":
                        left_features = hand_features
                    else:
                        right_features = hand_features

                    mp_drawing.draw_landmarks(
                        frame,
                        hand_landmarks,
                        mp_hands.HAND_CONNECTIONS
                    )

                features = left_features + right_features
                current_time = time.time()

                if (
                    current_time - last_save_time >= SAVE_INTERVAL
                    and sample_count < MAX_SAMPLES
                ):
                    writer.writerow([label] + features)
                    file.flush()

                    sample_count += 1
                    last_save_time = current_time

            cv2.putText(
                frame,
                f"Sign: {label}",
                (10, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2
            )

            cv2.putText(
                frame,
                f"Hands: {detected_hands}",
                (10, 70),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 0),
                2
            )

            cv2.putText(
                frame,
                f"Samples: {sample_count}/{MAX_SAMPLES}",
                (10, 105),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2
            )

            cv2.putText(
                frame,
                "Press Q to quit",
                (10, 140),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2
            )

            cv2.imshow("ISL Data Collection", frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

finally:
    camera.release()
    hands.close()
    cv2.destroyAllWindows()

print("\nData collection completed!")
print("Total samples collected:", sample_count)
print("Saved file:", file_path)


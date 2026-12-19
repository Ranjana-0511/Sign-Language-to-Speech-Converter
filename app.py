

import cv2
import mediapipe as mp
import numpy as np
import joblib
import pyttsx3
import threading
import queue
import time
from pathlib import Path
from utils import extract_landmarks

model_path = Path("model/sign_model.pkl")

if not model_path.exists():
    print("ERROR: Trained model not found!")
    raise SystemExit

model = joblib.load(model_path)

speech_queue = queue.Queue()

def speech_worker():
    engine = pyttsx3.init("sapi5")
    engine.setProperty("rate", 150)
    engine.setProperty("volume", 1.0)

    while True:
        letter = speech_queue.get()

        if letter is None:
            speech_queue.task_done()
            break

        try:
            print("Speaking:", letter)
            engine.say(letter)
            engine.runAndWait()
        except Exception as error:
            print("Speech error:", error)
        finally:
            speech_queue.task_done()

    engine.stop()

speech_thread = threading.Thread(target=speech_worker, daemon=True)
speech_thread.start()

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)

if not camera.isOpened():
    print("ERROR: Camera not detected!")
    hands.close()
    speech_queue.put(None)
    raise SystemExit

candidate = None
candidate_since = time.time()
last_announced = None
no_hand_since = None

print("Camera started successfully!")
print("Show your signs one by one.")
print("Press Q to quit.")

try:
    while True:
        success, frame = camera.read()

        if not success:
            break

        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb)

        prediction = "No hand detected"
        current_time = time.time()

        if results.multi_hand_landmarks:
            no_hand_since = None
            left_features = [0.0] * 63
            right_features = [0.0] * 63

            for hand_landmarks, handedness in zip(
                results.multi_hand_landmarks,
                results.multi_handedness
            ):
                features = extract_landmarks(hand_landmarks).tolist()
                hand_label = handedness.classification[0].label

                if hand_label == "Left":
                    left_features = features
                else:
                    right_features = features

                mp_drawing.draw_landmarks(
                    frame,
                    hand_landmarks,
                    mp_hands.HAND_CONNECTIONS
                )

            input_data = np.array(
                [left_features + right_features],
                dtype=np.float32
            )

            prediction = str(model.predict(input_data)[0])

            if prediction != candidate:
                candidate = prediction
                candidate_since = current_time

            if (
                current_time - candidate_since >= 0.8
                and prediction != last_announced
            ):
                speech_queue.put(prediction)
                last_announced = prediction
                print("Confirmed sign:", prediction)

        else:
            candidate = None

            if no_hand_since is None:
                no_hand_since = current_time

            if current_time - no_hand_since >= 0.7:
                last_announced = None

        cv2.putText(
            frame,
            f"Prediction: {prediction}",
            (20, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2
        )

        cv2.imshow("ISL Sign Recognition", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

finally:
    camera.release()
    hands.close()
    cv2.destroyAllWindows()
    speech_queue.put(None)
    speech_thread.join(timeout=10)


import numpy as np

def extract_landmarks(hand_landmarks):

    data = []

    for landmark in hand_landmarks.landmark:
        data.extend([
            landmark.x,
            landmark.y,
            landmark.z
        ])

    return np.array(data, dtype=np.float32)



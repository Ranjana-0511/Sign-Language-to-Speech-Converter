
import cv2
import mediapipe as mp
import numpy as np
import sklearn
import pandas as pd
import pyttsx3

print("All libraries imported successfully!")
print("OpenCV version:", cv2.__version__)
print("MediaPipe version:", mp.__version__)
print("NumPy version:", np.__version__)

engine = pyttsx3.init()
engine.say("Project setup successful")
engine.runAndWait()

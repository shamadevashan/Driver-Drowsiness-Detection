import math
import numpy as np
from scipy.spatial import distance as dist

# -----------------------------
# Euclidean Distance
# -----------------------------
def euclidean(point1, point2):
    return np.linalg.norm(np.array(point1) - np.array(point2))


# -----------------------------
# Eye Aspect Ratio (EAR)
# -----------------------------
def eye_aspect_ratio(eye):
    """
    eye : List of 6 eye landmark points
    """
    A = dist.euclidean(eye[1], eye[5])
    B = dist.euclidean(eye[2], eye[4])
    C = dist.euclidean(eye[0], eye[3])

    ear = (A + B) / (2.0 * C)
    return ear


# -----------------------------
# Mouth Aspect Ratio (MAR)
# -----------------------------
def mouth_aspect_ratio(mouth):
    """
    mouth : List of 8 mouth landmark points
    """
    A = dist.euclidean(mouth[1], mouth[7])
    B = dist.euclidean(mouth[2], mouth[6])
    C = dist.euclidean(mouth[3], mouth[5])

    D = dist.euclidean(mouth[0], mouth[4])

    mar = (A + B + C) / (3.0 * D)
    return mar


# -----------------------------
# Convert Landmark to Pixel
# -----------------------------
def landmark_to_point(landmark, width, height):
    x = int(landmark.x * width)
    y = int(landmark.y * height)
    return (x, y)


# -----------------------------
# Average EAR
# -----------------------------
def average_ear(left_eye, right_eye):
    leftEAR = eye_aspect_ratio(left_eye)
    rightEAR = eye_aspect_ratio(right_eye)
    return (leftEAR + rightEAR) / 2.0


# -----------------------------
# Draw Text
# -----------------------------
def draw_text(frame, text, x, y,
              color=(0, 255, 0),
              scale=0.7,
              thickness=2):
    import cv2
    cv2.putText(
        frame,
        text,
        (x, y),
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        color,
        thickness
    )


# -----------------------------
# Draw Rectangle
# -----------------------------
def draw_rectangle(frame, x1, y1, x2, y2,
                   color=(255, 0, 0),
                   thickness=2):
    import cv2
    cv2.rectangle(
        frame,
        (x1, y1),
        (x2, y2),
        color,
        thickness
    )


# -----------------------------
# FPS Calculator
# -----------------------------
class FPS:
    def __init__(self):
        self.prev = 0
        self.curr = 0

    def update(self):
        import time
        self.curr = time.time()
        fps = 1 / (self.curr - self.prev + 1e-6)
        self.prev = self.curr
        return int(fps)

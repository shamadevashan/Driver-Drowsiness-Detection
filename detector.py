import cv2
import mediapipe as mp
import time
import threading
import platform
import numpy as np
from datetime import datetime
from utils import landmark_to_point, average_ear, mouth_aspect_ratio

# -----------------------------
# MediaPipe Face Mesh
# -----------------------------
mp_face_mesh = mp.solutions.face_mesh

face_mesh = mp_face_mesh.FaceMesh(
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# -----------------------------
# Landmarks
# -----------------------------
LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]
MOUTH = [78, 81, 13, 311, 308, 402, 14, 178]

# Head Pose Points
HEAD_POINTS = [1, 33, 263, 61, 291, 199]

# -----------------------------
# Settings
# -----------------------------
EAR_THRESHOLD = 0.20
MAR_THRESHOLD = 0.60

DROWSY_TIME = 1        # seconds of closed eyes before "DROWSY"
YAWN_TIME = 2           # seconds of open mouth before "YAWNING"
LOOK_AWAY_TIME = 2      # seconds of sustained off-forward head pose before "DISTRACTED"

# How many consecutive frames without a detected face are tolerated
# before timers reset. Prevents a single dropped frame from wiping state.
MAX_MISSED_FRAMES = 5

eyes_closed_start = None
yawn_start = None
look_away_start = None
missed_frames = 0

last_closed_time = 0.0     # keeps last known closed-eye duration for display
alarm_playing = False       # guards against overlapping alarm threads

# -----------------------------
# Alarm (non-blocking, best-effort cross-platform beep)
# -----------------------------
def _play_alarm():
    global alarm_playing
    if alarm_playing:
        return
    alarm_playing = True
    try:
        system = platform.system()
        if system == "Windows":
            import winsound
            winsound.Beep(1500, 400)
        elif system == "Darwin":
            import os
            os.system("afplay /System/Library/Sounds/Sosumi.aiff")
        else:
            # Linux / fallback: terminal bell
            print("\a", end="", flush=True)
    except Exception:
        # Never let audio issues crash detection
        print("\a", end="", flush=True)
    finally:
        alarm_playing = False

def trigger_alarm():
    """Fire the alarm on a background thread so the video loop never blocks."""
    threading.Thread(target=_play_alarm, daemon=True).start()

# -----------------------------
# Head Pose
# -----------------------------
def get_head_pose(face_landmarks, frame):
    h, w, _ = frame.shape

    face2d = []
    face3d = []

    for idx in HEAD_POINTS:
        lm = face_landmarks.landmark[idx]
        x = int(lm.x * w)
        y = int(lm.y * h)

        face2d.append([x, y])
        face3d.append([x, y, lm.z * 3000])

    face2d = np.array(face2d, dtype=np.float64)
    face3d = np.array(face3d, dtype=np.float64)

    focal = w

    cam_matrix = np.array([
        [focal, 0, w/2],
        [0, focal, h/2],
        [0, 0, 1]
    ])

    dist = np.zeros((4, 1))

    success, rot_vec, trans_vec = cv2.solvePnP(
        face3d,
        face2d,
        cam_matrix,
        dist
    )

    rmat, _ = cv2.Rodrigues(rot_vec)
    angles, _, _, _, _, _ = cv2.RQDecomp3x3(rmat)

    x = angles[0] * 360
    y = angles[1] * 360

    if y < -15:
        return "LEFT"
    elif y > 15:
        return "RIGHT"
    elif x < -15:
        return "DOWN"
    elif x > 15:
        return "UP"
    else:
        return "FORWARD"

# -----------------------------
# Detection Engine
# -----------------------------
def detect(frame):
    global eyes_closed_start, yawn_start, look_away_start
    global missed_frames, last_closed_time

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb)

    ear = 0
    mar = 0
    drowsy = False
    yawning = False
    distracted = False
    closed_time = last_closed_time

    status = "AWAKE"
    color = (0, 255, 0)
    head_direction = "FORWARD"

    if results.multi_face_landmarks:
        missed_frames = 0
        h, w, _ = frame.shape

        for face in results.multi_face_landmarks:
            left_eye = []
            right_eye = []
            mouth = []

            head_direction = get_head_pose(face, frame)

            for idx in LEFT_EYE:
                p = landmark_to_point(face.landmark[idx], w, h)
                left_eye.append(p)
                cv2.circle(frame, p, 1, (0, 255, 0), -1)

            for idx in RIGHT_EYE:
                p = landmark_to_point(face.landmark[idx], w, h)
                right_eye.append(p)
                cv2.circle(frame, p, 1, (0, 255, 0), -1)

            for idx in MOUTH:
                p = landmark_to_point(face.landmark[idx], w, h)
                mouth.append(p)
                cv2.circle(frame, p, 1, (255, 0, 0), -1)

            ear = average_ear(left_eye, right_eye)
            mar = mouth_aspect_ratio(mouth)

            # ---------------- Eyes / Drowsiness ----------------
            if ear < EAR_THRESHOLD:
                if eyes_closed_start is None:
                    eyes_closed_start = time.time()

                closed_time = time.time() - eyes_closed_start
                last_closed_time = closed_time

                if closed_time >= DROWSY_TIME:
                    drowsy = True
            else:
                eyes_closed_start = None
                closed_time = 0
                last_closed_time = 0

            # ---------------- Yawn ----------------
            if mar > MAR_THRESHOLD:
                if yawn_start is None:
                    yawn_start = time.time()

                if time.time() - yawn_start >= YAWN_TIME:
                    yawning = True
                    cv2.putText(frame, "YAWNING DETECTED", (20, 340),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 255), 2)
            else:
                yawn_start = None

            # ---------------- Head Pose / Distraction ----------------
            if head_direction != "FORWARD":
                if look_away_start is None:
                    look_away_start = time.time()

                if time.time() - look_away_start >= LOOK_AWAY_TIME:
                    distracted = True
            else:
                look_away_start = None

            # ---------------- Combine into overall status ----------------
            if drowsy:
                status = "DROWSY"
                color = (0, 0, 255)
            elif yawning:
                status = "YAWNING"
                color = (255, 0, 255)
            elif distracted:
                status = "DISTRACTED"
                color = (0, 165, 255)
            else:
                status = "AWAKE"
                color = (0, 255, 0)

            fatigue_alert = drowsy or yawning or distracted
            if fatigue_alert:
                trigger_alarm()

            # ---------------- Dashboard ----------------
            driver_state = "AT RISK" if fatigue_alert else "NORMAL"
            alarm_status = "ON" if fatigue_alert else "OFF"

            cv2.rectangle(frame, (10, 10), (270, 220), (30, 30, 30), -1)
            cv2.rectangle(frame, (10, 10), (270, 220), (0, 255, 255), 2)

            cv2.putText(frame, "AI DRIVER MONITOR", (20, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)

            cv2.putText(frame, f"Status : {status}", (20, 55),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

            cv2.putText(frame, f"Driver : {driver_state}", (20, 80),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

            cv2.putText(frame, f"EAR : {ear:.2f}", (20, 105),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

            cv2.putText(frame, f"MAR : {mar:.2f}", (20, 130),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

            cv2.putText(frame, f"Head : {head_direction}", (20, 155),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)

            cv2.putText(frame, f"Closed : {closed_time:.1f}s", (20, 180),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)

            cv2.putText(frame, f"Alarm : {alarm_status}", (20, 205),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                        (0, 0, 255) if fatigue_alert else (0, 255, 0), 1)

    else:
        # Tolerate a few dropped frames before wiping timers, so a single
        # missed detection doesn't reset an in-progress drowsy/yawn event.
        missed_frames += 1
        if missed_frames > MAX_MISSED_FRAMES:
            eyes_closed_start = None
            yawn_start = None
            look_away_start = None
            last_closed_time = 0

    return frame, ear, drowsy

# -----------------------------
# Main Runtime Execution (app.py Context)
# -----------------------------
if __name__ == "__main__":
    cap = cv2.VideoCapture(0)

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    window_name = "Driver Drowsiness Detection"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.setWindowProperty(window_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame, current_ear, is_drowsy = detect(frame)

        cv2.imshow(window_name, frame)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord('q'), ord('Q'), 27):
            break
        if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
            break

    cap.release()
    cv2.destroyAllWindows()
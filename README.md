# Driver Drowsiness & Fatigue Detection System

Real-time driver fatigue, yawn, and distraction monitoring system powered by OpenCV and MediaPipe Face Mesh.

## Features
- **Drowsiness Detection**: Tracks Eye Aspect Ratio (EAR) to detect prolonged eye closure.
- **Yawn Detection**: Monitors Mouth Aspect Ratio (MAR) to detect fatigue yawning.
- **Distraction Detection**: Real-time head pose estimation (`solvePnP`) to detect looking away (Left, Right, Up, Down).
- **Audio Alarm**: Non-blocking audio alert to warn drowsy or distracted drivers.
- **Live HUD Dashboard**: Visual overlays displaying current status, EAR/MAR scores, and head orientation.

## Requirements
- Python 3.10
- Webcam

## Installation
```bash
pip install -r requirements.txt
```

## Running the Application
```bash
python detector.py
```
Or double-click `run.bat` on Windows.

## Controls
- Press `q`, `Q`, or `ESC` to exit.

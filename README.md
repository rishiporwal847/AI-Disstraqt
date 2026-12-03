# 🎯 DissTraqt - Real-Time Distraction Detection System

**DissTraqt** is an AI-powered attention monitoring system combining **Ultralytics YOLO tracking**, **MediaPipe 3D solvePnP Face Mesh with Camera Perspective Compensation**, and an interactive **Flask Web Dashboard**.

---

## 🌟 Key Features

- **Multi-Person Tracking & Phone Detection**: YOLO object tracking (`class 0` person, `class 67` phone) with ByteTrack spatial proximity matching.
- **MediaPipe 3D `solvePnP` Face Analysis**:
  - **3D Perspective Head Pose**: Uses OpenCV `solvePnP` with camera perspective offset compensation ($\text{pitch}_{\text{adjusted}} = \text{pitch}_{\text{raw}} - \text{offset}$) so people sitting upright in front are not misclassified as head down.
  - **Head-Crop Fallback Detection**: Automatically crops and upscales person head bounding boxes when full-frame detection misses small/distant faces in wide classroom frames (>90% coverage).
  - **Iris Gaze Tracking**: Measures horizontal and vertical eye gaze displacement.
- **Optimized for Short Video Clips**: Preset detection thresholds optimized for ~18-second video clips.
- **Dynamic Dashboard Sensitivity Control**: Modify detection parameters live from the Web UI sliders; settings automatically sync to the running detector.
- **Glassmorphic Web Dashboard**: Real-time stats, interactive sliders, person timelines, screenshot captures, and JSON report export.

---

## 📁 Directory Structure

```
DissTraqt/
├── app.py                      # Flask REST API backend server
├── config.py                   # Centralized configuration & threshold manager
├── detector_web.py             # Main web-integrated detector runner
├── run_dashboard.py            # Web dashboard launcher script
├── start.bat                   # One-click launcher (server + detector + browser)
├── stop.bat                    # Stops running server & detector processes
├── requirements.txt            # Project dependencies
├── README.md                   # System documentation
├── SYSTEM_ARCHITECTURE.md      # Architecture design specification
│
├── assets/                     # Video assets & test files
│   └── classroom.mp4           # Default classroom video sample
│
├── dashboard_data/             # Data outputs & live config
│   ├── config.json             # Dynamic settings state
│   ├── reports/                # Exported JSON reports
│   └── screenshots/            # Violation screenshot captures
│
├── detector/                   # Core computer vision modules
│   ├── __init__.py             # Package initializer
│   ├── face_mesh.py            # MediaPipe 3D solvePnP & head crop engine
│   ├── yolo_tracker.py         # YOLO object tracking & phone proximity engine
│   ├── detector_core.py        # Combined distraction engine
│   └── detector.py             # Standalone CLI visual runner
│
└── templates/
    └── dashboard.html          # Modern glassmorphic monitoring dashboard
```

---

## 🚀 Quickstart Guide

### 1. Environment Setup

```powershell
# Create & activate virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# Install requirements
pip install -r requirements.txt
```

### 2. Run the App

Double-click **`start.bat`** (or run `.\start.bat` in terminal).

This automatically:
- Starts the Flask backend server (`app.py`)
- Launches the detector (`detector_web.py`)
- Opens the web dashboard at `http://localhost:5000`

### 3. Stop the App

Double-click **`stop.bat`** (or run `.\stop.bat` in terminal) to shut down the running server and detector processes, or close both terminal windows.

---

## ⚙️ Detection Thresholds & Live Customization

Fine-tune sensitivity live in the dashboard UI (`http://localhost:5000`):

| Parameter | Default | Description |
| :--- | :--- | :--- |
| **Phone Threshold** | `1.0s` | Seconds phone must be near person before triggering violation |
| **Gaze Away Threshold** | `1.0s` | Seconds gaze must look away before triggering violation |
| **Head Down Threshold** | `1.2s` | Seconds head must be tilted down/turned before triggering violation |
| **Gaze Angle Threshold** | `20.0°` | Iris offset sensitivity angle in degrees |
| **Head Pitch Threshold** | `22.0°` | Head tilt-down pitch threshold (perspective adjusted) |
| **Head Yaw Threshold** | `25.0°` | Head turn-side yaw threshold |
| **YOLO Confidence** | `0.25` | Object detection confidence threshold |
| **Grace Period** | `1.0s` | Flicker forgiveness period before resetting timers |

---

## 🔌 REST API Endpoints

- `GET /api/summary`: Active tracking count, statistics, and live view path.
- `GET /api/config`: Current detection configuration parameters.
- `POST /api/config`: Dynamically update live detection thresholds.
- `GET /api/violations`: All recorded violation events with screenshots.
- `POST /api/report/export`: Save a full JSON report to `dashboard_data/reports/`.
- `POST /api/reset`: Reset monitoring session data.
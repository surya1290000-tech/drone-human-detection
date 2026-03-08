# 🚁 Drone-Based Human Detection System

A full-stack web application for detecting humans in drone footage using YOLOv8 AI.

---

## ✅ Features

- **Admin Login** — username: `admin` / password: `admin`
- **Dashboard** — Real-time stats and detection history
- **Image Detection** — Upload drone images, detect & count humans
- **Video Detection** — Upload drone footage, get annotated output video
- **Live Camera** — Real-time webcam detection feed
- **YOLOv8 AI Engine** — Fast and accurate human detection

---

## 🚀 Quick Setup (PyCharm)

### Step 1: Install Python 3.9+
Download from https://python.org

### Step 2: Open project in PyCharm
- File → Open → Select `DroneHumanDetection` folder

### Step 3: Create Virtual Environment
In PyCharm terminal:
```bash
python -m venv venv
```

Activate it:
- Windows: `venv\Scripts\activate`
- Mac/Linux: `source venv/bin/activate`

### Step 4: Install Dependencies
```bash
pip install -r requirements.txt
```
> Note: This will download YOLOv8 weights automatically (~6MB) on first run.

### Step 5: Run the App
```bash
python app.py
```

### Step 6: Open Browser
Go to: **http://localhost:5000**

Login with: `admin` / `admin`

---

## 🎯 Using Custom Drone Detection Model

For better detection with drone imagery, download the dataset from:
**https://www.kaggle.com/datasets/roboflow/drone-human-detection**

### Training Steps:
1. Download dataset from Kaggle
2. Train with Ultralytics YOLO:
```bash
yolo task=detect mode=train model=yolov8n.pt data=data.yaml epochs=50 imgsz=640
```
3. Copy `runs/detect/train/weights/best.pt` → `models/best.pt`
4. Restart the app — it will auto-load your custom model!

---

## 📁 Project Structure

```
DroneHumanDetection/
├── app.py                  # Main Flask application
├── requirements.txt        # Python dependencies
├── models/                 # Place custom best.pt here
├── templates/
│   ├── base.html           # Base layout
│   ├── login.html          # Login page
│   ├── dashboard.html      # Main dashboard
│   ├── image_detection.html
│   ├── video_detection.html
│   └── live_camera.html
└── static/
    ├── css/style.css       # All styles
    ├── js/main.js          # Frontend JS
    ├── uploads/            # User uploaded files
    └── detected/           # Processed output files
```

---

## 🔧 Troubleshooting

- **Camera not working**: Allow browser camera permissions, ensure webcam is connected
- **Slow video processing**: Normal for large videos — YOLOv8 processes every frame
- **Model not found**: App falls back to standard YOLOv8 (detects people in general, not drone-specific)
- **Port in use**: Change `port=5000` to `port=5001` in `app.py`

from flask import Flask, render_template, request, redirect, url_for, session, jsonify, Response, send_from_directory
import os
import cv2
import numpy as np
from ultralytics import YOLO
import time
import json
from werkzeug.utils import secure_filename
from datetime import datetime
import base64
import threading

app = Flask(__name__)
app.secret_key = 'drone_detection_secret_key_2024'

UPLOAD_FOLDER_IMAGES = 'static/uploads/images'
UPLOAD_FOLDER_VIDEOS = 'static/uploads/videos'
DETECTED_FOLDER_IMAGES = 'static/detected/images'
DETECTED_FOLDER_VIDEOS = 'static/detected/videos'

for folder in [UPLOAD_FOLDER_IMAGES, UPLOAD_FOLDER_VIDEOS, DETECTED_FOLDER_IMAGES, DETECTED_FOLDER_VIDEOS]:
    os.makedirs(folder, exist_ok=True)

ALLOWED_IMAGE_EXTENSIONS = {'png', 'jpg', 'jpeg', 'gif', 'bmp', 'webp'}
ALLOWED_VIDEO_EXTENSIONS = {'mp4', 'avi', 'mov', 'mkv', 'webm'}

# Global model variable
model = None
model_lock = threading.Lock()

# Detection stats
detection_stats = {
    'total_images': 0,
    'total_videos': 0,
    'total_humans_detected': 0,
    'recent_detections': []
}

def load_model():
    global model
    try:
        # Try to load custom model if exists
        if os.path.exists('models/best.pt'):
            model = YOLO('models/best.pt')
            print("Loaded custom drone detection model")
        else:
            # Fall back to YOLOv8n pretrained
            model = YOLO('yolov8n.pt')
            print("Loaded YOLOv8n pretrained model (download custom model for better drone detection)")
    except Exception as e:
        print(f"Error loading model: {e}")
        model = None

def allowed_file(filename, allowed_extensions):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in allowed_extensions

def detect_humans_image(image_path, output_path):
    """Detect humans in an image and return count + annotated image path"""
    global model
    if model is None:
        load_model()
    if model is None:
        return 0, image_path

    try:
        img = cv2.imread(image_path)
        if img is None:
            return 0, image_path

        results = model(img, conf=0.35)
        human_count = 0
        annotated_img = img.copy()

        for result in results:
            boxes = result.boxes
            if boxes is not None:
                for box in boxes:
                    cls = int(box.cls[0])
                    conf = float(box.conf[0])
                    # Class 0 = person in COCO dataset
                    if cls == 0:
                        human_count += 1
                        x1, y1, x2, y2 = map(int, box.xyxy[0])
                        # Draw bounding box
                        cv2.rectangle(annotated_img, (x1, y1), (x2, y2), (0, 255, 100), 2)
                        # Draw label
                        label = f'Human {conf:.2f}'
                        label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)[0]
                        cv2.rectangle(annotated_img, (x1, y1 - label_size[1] - 6), (x1 + label_size[0], y1), (0, 255, 100), -1)
                        cv2.putText(annotated_img, label, (x1, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)

        # Add detection summary overlay
        overlay_text = f'Humans Detected: {human_count}'
        cv2.rectangle(annotated_img, (0, 0), (250, 40), (0, 0, 0), -1)
        cv2.putText(annotated_img, overlay_text, (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 100), 2)

        cv2.imwrite(output_path, annotated_img)
        return human_count, output_path
    except Exception as e:
        print(f"Detection error: {e}")
        return 0, image_path

def detect_humans_video(video_path, output_path, progress_callback=None):
    """Process video and detect humans frame by frame"""
    global model
    if model is None:
        load_model()
    if model is None:
        return 0, video_path

    try:
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            return 0, video_path

        fps = int(cap.get(cv2.CAP_PROP_FPS)) or 25
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

        max_humans = 0
        frame_count = 0

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            results = model(frame, conf=0.35)
            human_count = 0
            annotated_frame = frame.copy()

            for result in results:
                boxes = result.boxes
                if boxes is not None:
                    for box in boxes:
                        cls = int(box.cls[0])
                        conf = float(box.conf[0])
                        if cls == 0:
                            human_count += 1
                            x1, y1, x2, y2 = map(int, box.xyxy[0])
                            cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), (0, 255, 100), 2)
                            label = f'Human {conf:.2f}'
                            label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)[0]
                            cv2.rectangle(annotated_frame, (x1, y1 - label_size[1] - 6), (x1 + label_size[0], y1), (0, 255, 100), -1)
                            cv2.putText(annotated_frame, label, (x1, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)

            max_humans = max(max_humans, human_count)
            overlay_text = f'Humans: {human_count} | Frame: {frame_count}'
            cv2.rectangle(annotated_frame, (0, 0), (320, 40), (0, 0, 0), -1)
            cv2.putText(annotated_frame, overlay_text, (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 100), 2)

            out.write(annotated_frame)
            frame_count += 1

        cap.release()
        out.release()
        return max_humans, output_path
    except Exception as e:
        print(f"Video detection error: {e}")
        return 0, video_path

# Live camera generator
camera_active = False

def generate_frames():
    global model, camera_active
    if model is None:
        load_model()

    cap = cv2.VideoCapture(0)
    camera_active = True

    while camera_active:
        ret, frame = cap.read()
        if not ret:
            break

        human_count = 0
        if model:
            try:
                results = model(frame, conf=0.35)
                for result in results:
                    boxes = result.boxes
                    if boxes is not None:
                        for box in boxes:
                            cls = int(box.cls[0])
                            conf = float(box.conf[0])
                            if cls == 0:
                                human_count += 1
                                x1, y1, x2, y2 = map(int, box.xyxy[0])
                                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 100), 2)
                                label = f'Human {conf:.2f}'
                                label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)[0]
                                cv2.rectangle(frame, (x1, y1 - label_size[1] - 6), (x1 + label_size[0], y1), (0, 255, 100), -1)
                                cv2.putText(frame, label, (x1, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
            except:
                pass

        # Overlay
        cv2.rectangle(frame, (0, 0), (280, 40), (0, 0, 0), -1)
        cv2.putText(frame, f'LIVE | Humans: {human_count}', (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 100), 2)

        _, buffer = cv2.imencode('.jpg', frame)
        frame_bytes = buffer.tobytes()
        yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

    cap.release()

# ---- ROUTES ----

@app.route('/')
def index():
    if 'logged_in' in session:
        return redirect(url_for('dashboard'))
    return redirect(url_for('login'))

@app.route('/login', methods=['GET', 'POST'])
def login():
    error = None
    if request.method == 'POST':
        username = request.form.get('username', '')
        password = request.form.get('password', '')
        if username == 'admin' and password == 'admin':
            session['logged_in'] = True
            session['username'] = username
            return redirect(url_for('dashboard'))
        else:
            error = 'Invalid credentials. Use admin/admin'
    return render_template('login.html', error=error)

@app.route('/logout')
def logout():
    session.clear()
    return redirect(url_for('login'))

@app.route('/dashboard')
def dashboard():
    if 'logged_in' not in session:
        return redirect(url_for('login'))
    return render_template('dashboard.html', stats=detection_stats)

@app.route('/image-detection', methods=['GET', 'POST'])
def image_detection():
    if 'logged_in' not in session:
        return redirect(url_for('login'))

    result = None
    if request.method == 'POST':
        if 'image' not in request.files:
            return render_template('image_detection.html', error='No file selected')
        file = request.files['image']
        if file.filename == '':
            return render_template('image_detection.html', error='No file selected')
        if file and allowed_file(file.filename, ALLOWED_IMAGE_EXTENSIONS):
            filename = secure_filename(file.filename)
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S_')
            filename = timestamp + filename
            upload_path = os.path.join(UPLOAD_FOLDER_IMAGES, filename)
            file.save(upload_path)

            output_filename = 'detected_' + filename
            output_path = os.path.join(DETECTED_FOLDER_IMAGES, output_filename)

            human_count, detected_path = detect_humans_image(upload_path, output_path)

            detection_stats['total_images'] += 1
            detection_stats['total_humans_detected'] += human_count
            detection_stats['recent_detections'].insert(0, {
                'type': 'Image',
                'filename': filename,
                'humans': human_count,
                'time': datetime.now().strftime('%H:%M:%S %d-%m-%Y')
            })
            detection_stats['recent_detections'] = detection_stats['recent_detections'][:10]

            result = {
                'original': upload_path,
                'detected': detected_path,
                'humans': human_count,
                'filename': filename
            }
    return render_template('image_detection.html', result=result)

@app.route('/video-detection', methods=['GET', 'POST'])
def video_detection():
    if 'logged_in' not in session:
        return redirect(url_for('login'))

    result = None
    if request.method == 'POST':
        if 'video' not in request.files:
            return render_template('video_detection.html', error='No file selected')
        file = request.files['video']
        if file.filename == '':
            return render_template('video_detection.html', error='No file selected')
        if file and allowed_file(file.filename, ALLOWED_VIDEO_EXTENSIONS):
            filename = secure_filename(file.filename)
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S_')
            filename = timestamp + filename
            upload_path = os.path.join(UPLOAD_FOLDER_VIDEOS, filename)
            file.save(upload_path)

            output_filename = 'detected_' + filename.rsplit('.', 1)[0] + '.mp4'
            output_path = os.path.join(DETECTED_FOLDER_VIDEOS, output_filename)

            human_count, detected_path = detect_humans_video(upload_path, output_path)

            detection_stats['total_videos'] += 1
            detection_stats['total_humans_detected'] += human_count
            detection_stats['recent_detections'].insert(0, {
                'type': 'Video',
                'filename': filename,
                'humans': human_count,
                'time': datetime.now().strftime('%H:%M:%S %d-%m-%Y')
            })
            detection_stats['recent_detections'] = detection_stats['recent_detections'][:10]

            result = {
                'original': upload_path,
                'detected': detected_path,
                'humans': human_count,
                'filename': filename
            }
    return render_template('video_detection.html', result=result)

@app.route('/live-camera')
def live_camera():
    if 'logged_in' not in session:
        return redirect(url_for('login'))
    return render_template('live_camera.html')

@app.route('/video_feed')
def video_feed():
    if 'logged_in' not in session:
        return jsonify({'error': 'Unauthorized'}), 401
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/stop_camera', methods=['POST'])
def stop_camera():
    global camera_active
    camera_active = False
    return jsonify({'status': 'stopped'})

@app.route('/api/stats')
def api_stats():
    if 'logged_in' not in session:
        return jsonify({'error': 'Unauthorized'}), 401
    return jsonify(detection_stats)

if __name__ == '__main__':
    print("=" * 60)
    print("  DRONE HUMAN DETECTION SYSTEM")
    print("  Loading YOLO model...")
    load_model()
    print("  Server starting at http://localhost:5000")
    print("  Login: admin / admin")
    print("=" * 60)
    app.run(debug=True, host='0.0.0.0', port=5000, threaded=True)

import cv2
import os
import re
import json
import random
import string
import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from flask import Flask, request, render_template, redirect, session, url_for, Response, jsonify, send_from_directory, send_file
from datetime import date, datetime
import numpy as np
from sklearn.neighbors import KNeighborsClassifier
import pandas as pd
import joblib
import time
import threading
import shutil
from werkzeug.security import generate_password_hash, check_password_hash
from itsdangerous import URLSafeTimedSerializer, BadSignature, SignatureExpired

# Load email config
try:
    from email_config import MAIL_SERVER, MAIL_PORT, MAIL_USERNAME, MAIL_PASSWORD, MAIL_FROM
    EMAIL_CONFIGURED = (
        MAIL_USERNAME != 'your_email@gmail.com' and
        MAIL_PASSWORD != 'your_app_password_here'
    )
except ImportError:
    EMAIL_CONFIGURED = False
    MAIL_SERVER = MAIL_PORT = MAIL_USERNAME = MAIL_PASSWORD = MAIL_FROM = None

# Defining Flask App
app = Flask(__name__)
app.secret_key = 'admin_secret_key'

# Global variables for camera stream and auto-detect
video_capture = None
frame_lock = threading.Lock()
camera_lock = threading.Lock() # Global hardware lock to prevent concurrent device crashing
current_frame = None
auto_detect_target = None
auto_detect_start_time = 0

# Real-time face detection tracking (shows detected face in UI, registered or unknown)
latest_detected_face = None
detected_face_lock = threading.Lock()

# Store the latest successful scan to show in the UI immediately
latest_scan_result = None

# Saving Date today in 2 different formats
datetoday = date.today().strftime("%m_%d_%y")
datetoday2 = date.today().strftime("%d-%B-%Y")

# Initializing Face Detector (frontal face)
face_detector = cv2.CascadeClassifier('haarcascade_frontalface_default.xml')
# Eye detector for multi-stage face verification (eliminates background false positives)
eye_detector = cv2.CascadeClassifier('haarcascade_eye.xml')

# Setup Directories
for folder in ['Attendance', 'static', 'static/faces']:
    if not os.path.isdir(folder):
        os.makedirs(folder)

USERS_FILE = 'users.json'
if not os.path.isfile(USERS_FILE):
    with open(USERS_FILE, 'w') as f:
        json.dump([], f)

if f'Attendance-{datetoday}.csv' not in os.listdir('Attendance'):
    with open(f'Attendance/Attendance-{datetoday}.csv', 'w') as f:
        f.write('Name,Roll,Time')

serializer = URLSafeTimedSerializer(app.secret_key)

def send_email(to_address, subject, html_body):
    """Send an HTML email via SMTP. Returns True on success, False otherwise."""
    if not EMAIL_CONFIGURED:
        print(f"[Email] Not configured. Would have sent to {to_address}: {subject}")
        return False
    try:
        msg = MIMEMultipart('alternative')
        msg['Subject'] = subject
        msg['From'] = MAIL_FROM
        msg['To'] = to_address
        msg.attach(MIMEText(html_body, 'html'))
        with smtplib.SMTP(MAIL_SERVER, MAIL_PORT) as server:
            server.ehlo()
            server.starttls()
            server.login(MAIL_USERNAME, MAIL_PASSWORD)
            server.sendmail(MAIL_USERNAME, to_address, msg.as_string())
        print(f"[Email] Sent '{subject}' to {to_address}")
        return True
    except Exception as e:
        print(f"[Email] Failed to send to {to_address}: {e}")
        return False

def load_users():
    try:
        with open(USERS_FILE, 'r') as f:
            return json.load(f)
    except Exception:
        return []


def save_users(users):
    with open(USERS_FILE, 'w') as f:
        json.dump(users, f, indent=2)


def get_user_by_identifier(identifier, users):
    for user in users:
        if user.get('username') == identifier or user.get('email') == identifier:
            return user
    return None


def get_user_by_email(email, users):
    for user in users:
        if user.get('email') == email:
            return user
    return None


def generate_token(email, purpose):
    return serializer.dumps({'email': email, 'purpose': purpose})


def confirm_token(token, expiration=3600):
    try:
        data = serializer.loads(token, max_age=expiration)
        return data
    except SignatureExpired:
        return 'expired'
    except BadSignature:
        return None


def normalize_date_string(target_date):
    if not target_date:
        return datetoday
    target_date = str(target_date).strip()
    if re.match(r'^\d{4}-\d{2}-\d{2}$', target_date):
        try:
            return datetime.strptime(target_date, '%Y-%m-%d').strftime('%m_%d_%y')
        except ValueError:
            pass
    if re.match(r'^\d{2}/\d{2}/\d{4}$', target_date):
        try:
            return datetime.strptime(target_date, '%m/%d/%Y').strftime('%m_%d_%y')
        except ValueError:
            pass
    if re.match(r'^\d{2}-[A-Za-z]+-\d{4}$', target_date):
        try:
            return datetime.strptime(target_date, '%d-%B-%Y').strftime('%m_%d_%y')
        except ValueError:
            pass
    return target_date


def get_camera():
    global video_capture
    if video_capture is None or not video_capture.isOpened():
        # CAP_DSHOW is much faster on Windows for initialization
        video_capture = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        video_capture.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        video_capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        video_capture.set(cv2.CAP_PROP_FPS, 30)
        video_capture.set(cv2.CAP_PROP_BUFFERSIZE, 1) # Max speed
    return video_capture

def release_camera():
    global video_capture
    if video_capture is not None:
        video_capture.release()
        video_capture = None

def totalreg():
    return len(os.listdir('static/faces'))

def extract_faces(img):
    if img is not None and img.size > 0:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        return face_detector.detectMultiScale(gray, 1.1, 5, minSize=(60, 60))
    return []

def verify_face_with_eyes(frame, x, y, w, h):
    """Validate a detected face region by checking for eyes inside it.
    Returns True only if at least 1 eye is detected inside the face ROI.
    This prevents background objects from being mistaken for faces."""
    # Crop just the face region and focus on the upper half (where eyes are)
    face_roi = frame[y:y+h, x:x+w]
    upper_half = face_roi[0:h//2, 0:w]  # Eyes are in the top 50% of the face
    if upper_half is None or upper_half.size == 0:
        return False
    gray_upper = cv2.cvtColor(upper_half, cv2.COLOR_BGR2GRAY)
    eyes = eye_detector.detectMultiScale(gray_upper, 1.1, 5, minSize=(20, 20))
    return len(eyes) >= 1  # Require at least 1 eye = confirmed human face

def identify_face(facearray):
    model_path = 'static/face_recognition_model.pkl'
    
    # Check if there are any registered users
    userlist = [u for u in os.listdir('static/faces') if os.path.isdir(f'static/faces/{u}')]
    
    # If no registered users, delete stale model and return Unknown
    if not userlist:
        if os.path.isfile(model_path):
            try:
                os.remove(model_path)
                print("[FaceID] No registered users - deleted stale model.")
            except:
                pass
        return ["Unknown"]
    
    # Model exists and users are registered: try to identify
    if os.path.isfile(model_path):
        model = joblib.load(model_path)
        try:
            # Use up to 5 neighbors for a majority vote - much more stable than 1
            k = min(5, len(model.classes_) * 5)
            distances, indices = model.kneighbors(facearray, n_neighbors=k)
            avg_dist = distances[0].mean()
            print(f"[FaceID] Avg distance: {avg_dist:.1f}")
            
            # Threshold: flattened 50x50 face pixels. 
            # A strict threshold of 2800 prevents unregistered faces from being wrongly accepted.
            if avg_dist > 2800:
                return ["Unknown"]
            
            # Majority vote across k neighbors
            neighbor_labels = [model.classes_[i] for i in indices[0]]
            winner = max(set(neighbor_labels), key=neighbor_labels.count)
            return [winner]
        except Exception as e:
            print(f"KNN error: {e}")
            return model.predict(facearray)
    return ["Unknown"]

def train_model():
    faces_list, labels_list = [], []
    userlist = os.listdir('static/faces')
    for user in userlist:
        if os.path.isdir(f'static/faces/{user}'):
            for imgname in os.listdir(f'static/faces/{user}'):
                img_path = f'static/faces/{user}/{imgname}'
                try:
                    img = cv2.imread(img_path)
                    if img is not None and img.size > 0:
                        resized_face = cv2.resize(img, (50, 50))
                        faces_list.append(resized_face.ravel())
                        labels_list.append(user)
                    else:
                        print(f"Skipping corrupt image: {img_path}")
                except Exception as e:
                    print(f"Failed to load {img_path}: {e}")
    if faces_list:
        # Use enough neighbors to allow meaningful majority voting
        num_neighbors = min(15, max(1, len(faces_list) // max(1, len(set(labels_list)))))
        print(f"[Training] {len(faces_list)} samples, {len(set(labels_list))} users, k={num_neighbors}")
        knn = KNeighborsClassifier(n_neighbors=num_neighbors, metric='euclidean')
        try:
            knn.fit(np.array(faces_list), labels_list)
            joblib.dump(knn, 'static/face_recognition_model.pkl')
            print("[Training] Model saved successfully.")
        except Exception as e:
            print(f"Training failed: {e}")

def extract_attendance(target_date=None):
    target_date = normalize_date_string(target_date)
    attendance_file = f'Attendance/Attendance-{target_date}.csv'
    if not os.path.isfile(attendance_file):
        with open(attendance_file, 'w') as f:
            f.write('Name,Roll,Time')
    df = pd.read_csv(attendance_file)
    return df['Name'], df['Roll'], df['Time'], len(df)

def add_attendance(name):
    global latest_scan_result
    if '_' not in name: return "ERROR"
    username, userid = name.split('_')[0], name.split('_')[1]
    
    # Verify the identified person actually exists in registered users
    user_folder = f'static/faces/{name}'
    if not os.path.isdir(user_folder):
        print(f"[Attendance] Rejected unknown user: {name} (folder not found)")
        return "ERROR"
    
    current_time = datetime.now().strftime("%H:%M:%S")
    attendance_file = f'Attendance/Attendance-{datetoday}.csv'
    df = pd.read_csv(attendance_file)
    
    # Store result for UI polling
    timestamp = datetime.now().strftime("%I:%M:%S %p").lower()
    latest_scan_result = {
        "name": username,
        "roll": userid,
        "date": datetime.now().strftime("%m/%d/%Y"),
        "time": timestamp
    }
    
    if str(userid) not in list(df['Roll'].astype(str)):
        with open(attendance_file, 'a') as f:
            f.write(f'\n{username},{userid},{current_time}')
        return "SUCCESS"
    return "ALREADY_PRESENT"

def gen_frames(mode='detect'):
    global current_frame, auto_detect_target, auto_detect_start_time, latest_scan_result, latest_detected_face
    cap = get_camera()
    # Reset latest scan when camera restarts
    if mode == 'detect':
        latest_scan_result = None
        latest_detected_face = None

    # Local instance required per-thread to prevent OpenCV Assertion Failed crashes on scaleData evaluation
    stream_detector = cv2.CascadeClassifier('haarcascade_frontalface_default.xml')
    
    consecutive_failures = 0
    max_consecutive_failures = 5

    while True:
        try:
            with camera_lock:
                success, frame = cap.read()

            if not success:
                consecutive_failures += 1
                if consecutive_failures >= max_consecutive_failures:
                    # Reinitialize camera after multiple failures
                    release_camera()
                    cap = get_camera()
                    consecutive_failures = 0
                continue  # Skip this frame and try again
            
            # Reset failure counter on successful read
            consecutive_failures = 0

            # Process frame - wrap in try-except to handle any errors
            try:
                # Fast first-pass: scaleFactor=1.1, minNeighbors=5, minSize=80
                # Catches faces quickly; eye-gate eliminates background false positives
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                faces = stream_detector.detectMultiScale(gray, 1.1, 5, minSize=(80, 80))

                person_identified = None
                for (x, y, w, h) in faces:
                    # Eye-gate: minNeighbors=2 (very lenient) ensures real faces always pass
                    face_roi_gray = cv2.cvtColor(frame[y:y+h, x:x+w], cv2.COLOR_BGR2GRAY)
                    upper_half_gray = face_roi_gray[0:h//2, 0:w]
                    eyes_found = eye_detector.detectMultiScale(upper_half_gray, 1.1, 2, minSize=(15, 15))
                    if len(eyes_found) == 0:
                        continue  # Not a human face — skip

                    cv2.rectangle(frame, (x, y), (x + w, y + h), (99, 102, 241), 2)  # Purple box
                    
                    identified = 'Unknown'
                    if mode == 'detect':
                        if os.path.isfile('static/face_recognition_model.pkl'):
                            # Model exists: try to identify the face
                            face_roi = cv2.resize(frame[y:y+h, x:x+w], (50, 50))
                            identified = identify_face(face_roi.reshape(1, -1))[0]
                        # Always display label, even if no model exists (shows "Unknown")
                        cv2.putText(frame, str(identified), (x + 6, y - 6),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
                        
                        # Track detected face for real-time UI display
                        with detected_face_lock:
                            latest_detected_face = identified
                        
                        if identified != 'Unknown' and os.path.isdir(f'static/faces/{identified}'):
                            person_identified = identified

                # Auto-attendance: 0.1s stability → marks within 2-3 seconds of face appearing
                if mode == 'detect' and person_identified:
                    if auto_detect_target == person_identified:
                        elapsed = time.time() - auto_detect_start_time
                        if elapsed >= 0.1:
                            status = add_attendance(person_identified)
                            color = (0, 255, 0) if status == 'SUCCESS' else (0, 165, 255)
                            msg = 'Logged!' if status == 'SUCCESS' else 'Already Logged'
                            cv2.putText(frame, msg, (10, 50), cv2.FONT_HERSHEY_DUPLEX, 1.0, color, 2)
                            auto_detect_target = None  # Reset
                    else:
                        auto_detect_target = person_identified
                        auto_detect_start_time = time.time()
                else:
                    auto_detect_target = None

            except Exception as e:
                # If face detection fails, just continue with the frame as-is
                print(f"Error processing frame: {e}")


        except Exception as e:
            print(f"Outer loop error: {e}")
            continue

        with frame_lock:
            current_frame = frame.copy()

        try:
            ret, buffer = cv2.imencode('.jpg', frame)
            if ret and buffer is not None:
                yield (b'--frame\r\n' b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')
            else:
                # Skip frame if encoding failed
                continue
        except Exception as e:
            print(f"Error encoding frame: {e}")
            continue

# ROUTES
@app.route('/')
def index():
    if 'admin_logged_in' in session:
        return redirect(url_for('live_dashboard'))
    return render_template('login.html')

@app.route('/signup', methods=['GET', 'POST'])
def signup():
    if request.method == 'POST':
        username = request.form.get('username', '').strip()
        email = request.form.get('email', '').strip().lower()
        password = request.form.get('password', '')
        confirm_password = request.form.get('confirm_password', '')

        if not username or not email or not password or not confirm_password:
            return render_template('signup.html', error='Please complete all fields.')
        if '@' not in email or '.' not in email:
            return render_template('signup.html', error='Please enter a valid email address.')
        if password != confirm_password:
            return render_template('signup.html', error='Passwords do not match.')

        users = load_users()
        if get_user_by_identifier(username, users) or get_user_by_email(email, users):
            return render_template('signup.html', error='A user with that username or email already exists.')

        password_hash = generate_password_hash(password)
        users.append({
            'username': username,
            'email': email,
            'password_hash': password_hash,
            'verified': False
        })
        save_users(users)

        token = generate_token(email, 'verify')
        verify_link = url_for('verify_email', token=token, _external=True)

        # Build HTML email body
        email_body = f"""
        <div style="font-family:Arial,sans-serif;max-width:480px;margin:auto;background:#0f0f15;color:#e2e8f0;padding:32px;border-radius:16px;">
            <h2 style="color:#a78bfa">Welcome to Faceon 👁️</h2>
            <p>Hi <b>{username}</b>, thank you for signing up!</p>
            <p>Please verify your email address by clicking the button below:</p>
            <a href="{verify_link}" style="display:inline-block;margin:16px 0;padding:12px 28px;
               background:linear-gradient(135deg,#6366f1,#8b5cf6);color:#fff;border-radius:8px;
               text-decoration:none;font-weight:600;">✅ Verify Email</a>
            <p style="color:#64748b;font-size:12px;">If you didn't create this account, ignore this email.<br>This link expires in 1 hour.</p>
        </div>
        """

        email_sent = send_email(email, 'Verify your Faceon account', email_body)

        if email_sent:
            message = f'Account created! A verification email has been sent to {email}. Please check your inbox and verify before logging in.'
            return render_template('signup.html', message=message)
        else:
            # Fallback: show the link directly
            message = 'Account created! Email service not configured — use the link below to verify manually.'
            return render_template('signup.html', message=message, verify_link=verify_link)

    return render_template('signup.html')

@app.route('/verify/<token>')
def verify_email(token):
    data = confirm_token(token)
    if data == 'expired':
        return render_template('verify_email.html', error='Verification link expired. Please sign up again.')
    if not data or data.get('purpose') != 'verify':
        return render_template('verify_email.html', error='Invalid verification link.')

    users = load_users()
    user = get_user_by_email(data.get('email'), users)
    if not user:
        return render_template('verify_email.html', error='No account found for that verification link.')

    if user.get('verified'):
        return render_template('verify_email.html', message='Your email is already verified. You may log in now.')

    user['verified'] = True
    save_users(users)
    return render_template('verify_email.html', message='Email verified successfully. You can now log in.')

@app.route('/forgot-password', methods=['GET', 'POST'])
def forgot_password():
    if request.method == 'POST':
        email = request.form.get('email', '').strip().lower()
        if not email:
            return render_template('forgot_password.html', error='Please enter your email address.')

        users = load_users()
        user = get_user_by_email(email, users)
        if not user:
            return render_template('forgot_password.html', message='If an account exists, a reset link has been generated.')

        token = generate_token(email, 'reset')
        reset_link = url_for('reset_password', token=token, _external=True)

        email_body = f"""
        <div style="font-family:Arial,sans-serif;max-width:480px;margin:auto;background:#0f0f15;color:#e2e8f0;padding:32px;border-radius:16px;">
            <h2 style="color:#a78bfa">Password Reset - Faceon</h2>
            <p>We received a request to reset the password for your account.</p>
            <a href="{reset_link}" style="display:inline-block;margin:16px 0;padding:12px 28px;
               background:linear-gradient(135deg,#6366f1,#8b5cf6);color:#fff;border-radius:8px;
               text-decoration:none;font-weight:600;">🔐 Reset Password</a>
            <p style="color:#64748b;font-size:12px;">If you didn't request this, ignore this email.<br>This link expires in 1 hour.</p>
        </div>
        """

        email_sent = send_email(email, 'Reset your Faceon password', email_body)

        if email_sent:
            return render_template('forgot_password.html', message=f'A password reset link has been sent to {email}. Please check your inbox.')
        else:
            message = 'Email service not configured — use the link below to reset manually.'
            return render_template('forgot_password.html', message=message, reset_link=reset_link)

    return render_template('forgot_password.html')

@app.route('/reset-password/<token>', methods=['GET', 'POST'])
def reset_password(token):
    data = confirm_token(token)
    if data == 'expired':
        return render_template('reset_password.html', error='Reset link expired. Please request a new reset.')
    if not data or data.get('purpose') != 'reset':
        return render_template('reset_password.html', error='Invalid or tampered reset link.')

    if request.method == 'POST':
        password = request.form.get('password', '')
        confirm_password = request.form.get('confirm_password', '')
        if not password or not confirm_password:
            return render_template('reset_password.html', error='Please complete both password fields.')
        if password != confirm_password:
            return render_template('reset_password.html', error='Passwords do not match.')

        users = load_users()
        user = get_user_by_email(data.get('email'), users)
        if not user:
            return render_template('reset_password.html', error='No account found for that reset link.')

        user['password_hash'] = generate_password_hash(password)
        user['verified'] = True
        save_users(users)
        return render_template('reset_password.html', message='Password reset successful. You can now log in.')

    return render_template('reset_password.html', email=data.get('email'))

@app.route('/login', methods=['POST'])
def login():
    identifier = request.form.get('username', '').strip()
    password = request.form.get('password', '')

    if identifier == 'admin' and password == 'admin':
        session['admin_logged_in'] = True
        return redirect(url_for('live_dashboard'))

    users = load_users()
    user = get_user_by_identifier(identifier, users)
    if not user:
        return render_template('login.html', error='Invalid username or password.')
    if not user.get('verified'):
        return render_template('login.html', error='Email not verified. Please verify your email.')
    if not check_password_hash(user.get('password_hash', ''), password):
        return render_template('login.html', error='Invalid username or password.')

    session['admin_logged_in'] = True
    session['user_email'] = user.get('email')
    return redirect(url_for('live_dashboard'))

@app.route('/logout')
def logout():
    session.pop('admin_logged_in', None)
    session.pop('user_email', None)
    release_camera()
    return redirect(url_for('index'))

@app.route('/live_dashboard')
def live_dashboard():
    if 'admin_logged_in' not in session: return redirect(url_for('index'))
    release_camera()
    names, rolls, times, total_logs = extract_attendance()
    return render_template('live_dashboard.html', 
                           names=names, rolls=rolls, times=times, l=total_logs, 
                           datetoday2=datetoday2, datetoday=datetoday, current_page='live_dashboard')

@app.route('/manage_users')
def manage_users():
    if 'admin_logged_in' not in session: return redirect(url_for('index'))
    release_camera()
    user_list = [u for u in os.listdir('static/faces') if os.path.isdir(os.path.join('static/faces', u))]
    return render_template('manage_users.html', user_list=user_list, current_page='manage_users')

# APIs

@app.route('/video_feed/<mode>')
def video_feed(mode):
    if 'admin_logged_in' not in session: return "Unauthorized", 403
    return Response(gen_frames(mode), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/api/stop_camera', methods=['POST'])
def api_stop_camera():
    release_camera()
    return jsonify({"status": "SUCCESS"})

@app.route('/api/scan_status')
def api_scan_status():
    global latest_scan_result
    if latest_scan_result:
        # Return the result and clear it so we don't repeatedly show it
        result = latest_scan_result
        # latest_scan_result = None # Handled by /api/clear_scan or timeout in JS
        return jsonify({"status": "LOGGED", "data": result})
    return jsonify({"status": "SCANNING"})

@app.route('/api/detected_face')
def api_detected_face():
    """Return the currently detected face (registered name or 'Unknown')"""
    if 'admin_logged_in' not in session: return jsonify({"status": "ERROR"}), 403
    with detected_face_lock:
        face = latest_detected_face
    if face:
        return jsonify({"status": "DETECTED", "face": face})
    return jsonify({"status": "NO_DETECTION"})

@app.route('/api/clear_scan')
def api_clear_scan():
    global latest_scan_result
    latest_scan_result = None
    return jsonify({"status": "SUCCESS"})

@app.route('/api/add_user', methods=['POST'])
def api_add_user():
    if 'admin_logged_in' not in session: return jsonify({"status": "ERROR"})
    newusername = request.form.get('newusername')
    newuserid = request.form.get('newuserid')
    if not newusername or not newuserid: return jsonify({"status": "ERROR", "message": "Missing info."})

    userfolder = f'static/faces/{newusername}_{newuserid}'
    if not os.path.exists(userfolder): os.makedirs(userfolder)

    try:
        img_captured = 0
        # ── FAST CAPTURE SETTINGS ──────────────────────────────────────────────
        MIN_SAMPLES = 20   # Minimum acceptable samples
        MAX_SAMPLES = 40   # Stop early once we have this many
        TIMEOUT     = 8    # Hard time limit: 8 seconds
        # ───────────────────────────────────────────────────────────────────────
        start_time  = time.time()
        last_capture = 0

        # Open a dedicated camera for registration so it works
        # even if the live stream camera is not running
        with camera_lock:
            reg_cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
            reg_cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            reg_cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            reg_cap.set(cv2.CAP_PROP_FPS, 30)
            reg_cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        if not reg_cap.isOpened():
            return jsonify({"status": "ERROR", "message": "Camera not accessible. Please try again."})

        # Relaxed detector: balanced params to catch faces quickly
        local_detector = cv2.CascadeClassifier('haarcascade_frontalface_default.xml')

        while (time.time() - start_time) < TIMEOUT:
            ret, frame = reg_cap.read()
            if not ret or frame is None:
                time.sleep(0.01)
                continue

            # Also publish to current_frame so the live stream widget remains updated
            with frame_lock:
                current_frame = frame.copy()

            current_time = time.time()
            # Capture as fast as possible — no artificial delay
            if (current_time - last_capture) > 0.05:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                # Relaxed params: scaleFactor=1.1, minNeighbors=4, minSize=80
                faces = local_detector.detectMultiScale(gray, 1.1, 4, minSize=(80, 80))

                if len(faces) > 0:
                    (x, y, w, h) = faces[0]
                    face_roi = frame[y:y+h, x:x+w]
                    if face_roi is not None and face_roi.size > 0:
                        cv2.imwrite(f'{userfolder}/{newusername}_{img_captured}.jpg', face_roi)
                        img_captured += 1
                        last_capture = current_time

            if img_captured >= MAX_SAMPLES:
                break

    except Exception as e:
        print(f"Registration Loop Error: {e}")
        return jsonify({"status": "ERROR", "message": f"Hardware error: {str(e)}"})
    finally:
        # ── ALWAYS release the registration camera after use ──────────────────
        try:
            reg_cap.release()
        except Exception:
            pass

    if img_captured >= MIN_SAMPLES:
        try:
            train_model()
            return jsonify({
                "status": "SUCCESS",
                "message": f"User registered with {img_captured} face samples in {time.time() - start_time:.1f}s. Model trained!",
                "samples": [f'/static/faces/{newusername}_{newuserid}/{newusername}_{i}.jpg' for i in range(min(5, img_captured))]
            })
        except Exception as e:
            print(f"Training error: {e}")
            return jsonify({"status": "ERROR", "message": "Face captured, but training failed."})

    # Not enough samples — clean up
    try: shutil.rmtree(userfolder, ignore_errors=True)
    except: pass
    return jsonify({"status": "ERROR", "message": f"Only captured {img_captured} samples (need {MIN_SAMPLES}). Make sure your face is visible and well-lit."})

@app.route('/api/get_attendance')
def api_get_attendance():
    if 'admin_logged_in' not in session: return jsonify({"status": "ERROR"})
    target_date = normalize_date_string(request.args.get('date', datetoday))
    
    if not all(c.isalnum() or c in '_-' for c in target_date):
        return jsonify({"status": "ERROR", "message": "Invalid date format"})

    names, rolls, times, total_logs = extract_attendance(target_date)
    return jsonify({
        "status": "SUCCESS", 
        "logs": [{"name": n, "roll": r, "time": t} for n, r, t in zip(names, rolls, times)]
    })

@app.route('/api/delete_attendance', methods=['POST'])
def api_delete_attendance():
    if 'admin_logged_in' not in session: return jsonify({"status": "ERROR"})
    data = request.get_json()
    target_date = normalize_date_string(data.get('date', datetoday))
    userid = data.get('userid')
    
    if not userid: return jsonify({"status": "ERROR", "message": "Missing User ID"})

    attendance_file = f'Attendance/Attendance-{target_date}.csv'
    if not os.path.isfile(attendance_file):
        return jsonify({"status": "ERROR", "message": "File not found"})
        
    df = pd.read_csv(attendance_file)
    df = df[df['Roll'].astype(str) != str(userid)]
    df.to_csv(attendance_file, index=False)
    
    return jsonify({"status": "SUCCESS", "message": "Record deleted."})

@app.route('/api/delete_user', methods=['POST'])
def api_delete_user():
    if 'admin_logged_in' not in session: return jsonify({"status": "ERROR"})
    data = request.get_json()
    username = data.get('username')
    userid = data.get('userid')
    
    folder_name = f"{username}_{userid}"
    target_path = os.path.join('static', 'faces', folder_name)
    
    if os.path.exists(target_path):
        try:
            shutil.rmtree(target_path)
            
            # Purge the user from all Attendance logs
            for filename in os.listdir('Attendance'):
                if filename.endswith('.csv'):
                    file_path = os.path.join('Attendance', filename)
                    try:
                        df = pd.read_csv(file_path)
                        # Remove matching Roll/User ID
                        df = df[df['Roll'].astype(str) != str(userid)]
                        df.to_csv(file_path, index=False)
                    except: continue

            train_model()
            return jsonify({"status": "SUCCESS", "message": f"User {username} deleted and logs purged."})
        except Exception as e:
            return jsonify({"status": "ERROR", "message": f"Server error: {str(e)}"})
            
    return jsonify({"status": "ERROR", "message": f"Could not find folder: {folder_name}"})

@app.route('/api/download_csv')
def api_download_csv():
    if 'admin_logged_in' not in session: return "Unauthorized", 403
    target_date = normalize_date_string(request.args.get('date', datetoday))
    if not all(c.isalnum() or c in '_-' for c in target_date): return "Bad Request", 400
    
    attendance_file = f'Attendance/Attendance-{target_date}.csv'
    if os.path.isfile(attendance_file):
        return send_file(attendance_file, as_attachment=True)
    return "File not found", 404

if __name__ == '__main__':
    app.run(debug=True, port=1000, threaded=True)
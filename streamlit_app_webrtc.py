import streamlit as st
import os
import subprocess
import pickle
import pandas as pd
import cv2
import numpy as np
from streamlit_webrtc import webrtc_streamer, WebRtcMode, RTCConfiguration
from datetime import datetime

BASE_DIR = os.path.dirname(__file__)
DATASET_DIR = os.path.join(BASE_DIR, "dataset")
ATTENDANCE_FILE = os.path.join(BASE_DIR, "attendance.csv")
LABELS_FILE = os.path.join(BASE_DIR, "labels.pkl")
TRAIN_SCRIPT = os.path.join(BASE_DIR, "train.py")
RECOGNIZE_SCRIPT = os.path.join(BASE_DIR, "recognize.py")

st.set_page_config(page_title="Face Recognition Dashboard", layout="wide")

st.title("Face Recognition Dashboard")
st.write("Capture faces, train, and run recognition — now with better camera streaming.")

# Sidebar
with st.sidebar:
    st.header("Controls")
    if st.button("Train model"):
        st.info("Training started...")
        python_exe = os.path.join(BASE_DIR, "face-recognition", "Scripts", "python.exe")
        try:
            result = subprocess.run([python_exe, TRAIN_SCRIPT], capture_output=True, text=True)
            st.code(result.stdout)
            if result.returncode != 0:
                st.error(f"Training failed: {result.stderr}")
            else:
                st.success("Training complete!")
        except Exception as e:
            st.error(f"Error: {e}")

    if st.button("Start recognizer"):
        st.info("Opening recognition window...")
        python_exe = os.path.join(BASE_DIR, "face-recognition", "Scripts", "python.exe")
        try:
            subprocess.Popen([python_exe, RECOGNIZE_SCRIPT])
            st.success("Recognition started.")
        except Exception as e:
            st.error(f"Error: {e}")

    st.markdown("---")
    st.write(f"Dataset: {DATASET_DIR}")

# Main content
left, right = st.columns([2, 1])

with left:
    st.subheader("Live Camera Feed")
    
    person_name = st.text_input("Person name for capture")
    samples = st.number_input("Samples to capture", min_value=1, max_value=500, value=5)
    
    # Use streamlit-webrtc for reliable camera streaming
    rtc_config = RTCConfiguration({"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]})
    
    class VideoProcessor:
        def __init__(self):
            self.face_cascade = cv2.CascadeClassifier(
                cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
            )
            self.recognizer = None
            self.labels = {}
            self.last_frame = None
            self._load_model()
        
        def _load_model(self):
            try:
                self.recognizer = cv2.face.LBPHFaceRecognizer_create()
                if os.path.exists("trainer.yml"):
                    self.recognizer.read("trainer.yml")
            except:
                pass
            
            # Load labels
            if os.path.exists(LABELS_FILE):
                try:
                    with open(LABELS_FILE, 'rb') as f:
                        loaded = pickle.load(f)
                    # Normalize to id->name
                    if loaded:
                        first_key = next(iter(loaded))
                        if isinstance(first_key, str):
                            self.labels = {v: k for k, v in loaded.items()}
                        else:
                            self.labels = loaded
                except:
                    pass
        
        def recv(self, frame):
            img = frame.to_ndarray(format="bgr24")
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            faces = self.face_cascade.detectMultiScale(gray, 1.3, 5)
            
            for (x, y, w, h) in faces:
                roi = gray[y:y+h, x:x+w]
                name = "Unknown"
                if self.recognizer:
                    try:
                        id_, conf = self.recognizer.predict(roi)
                        if conf < 80:
                            name = self.labels.get(id_, f"User_{id_}")
                    except:
                        pass
                
                cv2.rectangle(img, (x, y), (x+w, y+h), (0, 255, 0), 2)
                cv2.putText(img, name, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            
            # Store frame for capture
            self.last_frame = gray.copy()
            
            return frame.from_ndarray(img, format="bgr24")
    
    webrtc_ctx = webrtc_streamer(
        key="face_recognition",
        mode=WebRtcMode.SENDRECV,
        rtc_configuration=rtc_config,
        media_stream_constraints={"video": True, "audio": False},
        async_processing=True,
        video_processor_factory=VideoProcessor,
    )
    
    # Capture button
    if st.button("Capture sample"):
        if not person_name:
            st.warning("Enter a person name first.")
        elif webrtc_ctx.video_processor is None or webrtc_ctx.video_processor.last_frame is None:
            st.warning("No frame available. Wait for camera to load.")
        else:
            frame = webrtc_ctx.video_processor.last_frame
            gray = frame
            face_cascade = cv2.CascadeClassifier(
                cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
            )
            faces = face_cascade.detectMultiScale(gray, 1.3, 5)
            
            if len(faces) == 0:
                st.info("No face detected.")
            else:
                person_dir = os.path.join(DATASET_DIR, person_name)
                os.makedirs(person_dir, exist_ok=True)
                saved = 0
                
                for (x, y, w, h) in faces:
                    for i in range(samples):
                        roi = gray[y:y+h, x:x+w]
                        fpath = os.path.join(person_dir, f"{person_name}_{int(datetime.now().timestamp())}_{i}.jpg")
                        cv2.imwrite(fpath, roi)
                        saved += 1
                
                st.success(f"Saved {saved} images to dataset/{person_name}/")

with right:
    st.subheader("Dataset")
    if os.path.exists(DATASET_DIR):
        persons = sorted([d for d in os.listdir(DATASET_DIR) if os.path.isdir(os.path.join(DATASET_DIR, d))])
        st.write(f"**{len(persons)}** person(s)")
        for p in persons:
            imgs = len([f for f in os.listdir(os.path.join(DATASET_DIR, p)) if f.endswith(('.jpg', '.png'))])
            st.write(f"  • {p}: {imgs} images")
    else:
        st.info("No dataset yet.")
    
    st.markdown("---")
    st.subheader("Attendance")
    if os.path.exists(ATTENDANCE_FILE):
        df = pd.read_csv(ATTENDANCE_FILE)
        st.dataframe(df.tail(10))
        csv = df.to_csv(index=False).encode('utf-8')
        st.download_button("Download", data=csv, file_name="attendance.csv", mime="text/csv")
    else:
        st.info("No attendance yet.")

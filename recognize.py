# recognize_attendance.py
import cv2
import numpy as np
import pickle
import pandas as pd
import os
from datetime import datetime
BASE_DIR = os.path.dirname(__file__)

# If True, allow marking attendance multiple times per day for the same person.
# Default False to keep the existing behavior (one mark per day per name).
ALLOW_MULTIPLE_PER_DAY = False

# -------------------------------
# Load cascade and recognizer
# -------------------------------
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
recognizer = cv2.face.LBPHFaceRecognizer_create()

# Check if trainer.yml exists
if not os.path.exists("trainer.yml"):
    print("❌ Error: 'trainer.yml' not found. Run train.py first.")
    exit()

recognizer.read("trainer.yml")

# -------------------------------
# Load and fix label mappings
# -------------------------------
if not os.path.exists("labels.pkl"):
    print("⚠️ Warning: 'labels.pkl' not found. Names will be shown as IDs.")
    labels = {}
else:
    with open("labels.pkl", "rb") as f:
        original_labels = pickle.load(f)

    # Reverse mapping to make it {id: name}
    labels = {}
    # Determine format: if keys are str names and values are ints (name->id), invert it
    # If keys are ints (or numeric strings) and values are str names (id->name), normalize to int->name
    try:
        sample_key = next(iter(original_labels))
    except StopIteration:
        original_labels = {}
        sample_key = None

    if sample_key is None:
        labels = {}
    else:
        # name->id (e.g. {'alice': 0})
        if isinstance(sample_key, str) and isinstance(original_labels[sample_key], int):
            labels = {v: k for k, v in original_labels.items()}
        else:
            # id->name, but keys might be strings representing ints
            normalized = {}
            for k, v in original_labels.items():
                try:
                    kid = int(k)
                except Exception:
                    kid = k
                normalized[kid] = v
            labels = normalized

print("✅ Loaded labels:", labels)

# -------------------------------
# Initialize attendance DataFrame
# -------------------------------
attendance = pd.DataFrame(columns=["Name", "Date", "Time"])

# -------------------------------
# Start webcam
# -------------------------------
cam = cv2.VideoCapture(0)
if not cam.isOpened():
    print("❌ Error: Could not access webcam.")
    exit()

print("✅ Press ESC to stop and save attendance.\n")

# -------------------------------
# Recognition Loop
# -------------------------------
while True:
    ret, frame = cam.read()
    if not ret:
        print("⚠️ Frame not captured. Exiting...")
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=5)

    for (x, y, w, h) in faces:
        roi = gray[y:y+h, x:x+w]
        id_, conf = recognizer.predict(roi)

        # Lower conf = better match
        if conf < 60:
            name = labels.get(id_, f"User_{id_}")

            # Mark attendance only once per day per name
            today = datetime.now().strftime("%Y-%m-%d")
            if not ((attendance["Name"] == name) & (attendance["Date"] == today)).any():
                now = datetime.now()
                date = now.strftime("%Y-%m-%d")
                time = now.strftime("%H:%M:%S")
                attendance.loc[len(attendance)] = [name, date, time]
                print(f"✅ Marked attendance for {name} at {time}")

        else:
            name = "Unknown"

        # Draw rectangle and name
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
        cv2.putText(frame, name, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

    cv2.imshow("Attendance System", frame)

    # Press ESC to stop
    if cv2.waitKey(1) & 0xFF == 27:
        break

# -------------------------------
# Cleanup and Save Attendance
# -------------------------------
cam.release()
cv2.destroyAllWindows()

attendance_file = os.path.join(BASE_DIR, "attendance.csv")
try:
    if os.path.exists(attendance_file):
        old_data = pd.read_csv(attendance_file)
        if ALLOW_MULTIPLE_PER_DAY:
            attendance = pd.concat([old_data, attendance])
        else:
            attendance = pd.concat([old_data, attendance]).drop_duplicates(
                subset=["Name", "Date"], keep="last"
            )

    attendance.to_csv(attendance_file, index=False)
    print(f"✅ Attendance saved to {attendance_file} ({len(attendance)} rows)")
except Exception as e:
    print(f"❌ Failed to save attendance to {attendance_file}: {e}")

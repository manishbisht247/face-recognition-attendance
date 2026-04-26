import numpy as np
import os
import sys
import pickle
import cv2

def safe_print(*args, **kwargs):
    """Print using stdout.buffer with utf-8 encoding and replace errors.

    This avoids UnicodeEncodeError on Windows consoles that can't handle emoji.
    """
    sep = kwargs.get("sep", " ")
    end = kwargs.get("end", "\n")
    try:
        text = sep.join(str(a) for a in args) + end
        sys.stdout.buffer.write(text.encode("utf-8", errors="replace"))
    except Exception:
        # fallback
        print(*args, **kwargs)

# -------------------------------
# Paths and recognizer setup
# -------------------------------
base_dir = "dataset"
recognizer = cv2.face.LBPHFaceRecognizer_create()

faces = []
labels = []
name_to_id = {}  # correct mapping: {name: id}
current_id = 0
# -------------------------------
# Load dataset and assign IDs (deterministic order)
# -------------------------------
# Sort directory listing so IDs are consistent between runs
for person in sorted(os.listdir(base_dir)):
    person_path = os.path.join(base_dir, person)
    if not os.path.isdir(person_path):
        continue

    safe_print(f"Processing images for: {person}")

    # Assign numeric ID to each person
    name_to_id[person] = current_id

    for img_name in os.listdir(person_path):
        img_path = os.path.join(person_path, img_name)
        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            safe_print(f"Skipping unreadable file: {img_path}")
            continue
        faces.append(img)
        labels.append(current_id)

    current_id += 1

# -------------------------------
# Train recognizer (ensure we have data)
# -------------------------------
if len(faces) == 0:
    safe_print("No faces found in dataset. Add images with face_capture.py and try again.")
else:
    safe_print("\nTraining the model...")
    recognizer.train(faces, np.array(labels))
    recognizer.save("trainer.yml")

    # -------------------------------
    # Save id->name mapping (explicit and easy to use)
    # -------------------------------
    id_to_name = {v: k for k, v in name_to_id.items()}
    with open("labels.pkl", "wb") as f:
        pickle.dump(id_to_name, f)

    safe_print("\nTraining complete.")
    safe_print("Model saved as trainer.yml")
    safe_print("Label map saved as labels.pkl (id -> name)")
    safe_print("Mapping:", id_to_name)

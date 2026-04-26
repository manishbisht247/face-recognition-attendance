import cv2
import os

# -------------------------------
# Create dataset directory
# -------------------------------
dataset_dir = "dataset"
if not os.path.exists(dataset_dir):
    os.makedirs(dataset_dir)

# -------------------------------
# Ask for user info
# -------------------------------
name = input("Enter the name of the person: ").strip()
person_dir = os.path.join(dataset_dir, name)
os.makedirs(person_dir, exist_ok=True)

# -------------------------------
# Ask how many images to capture
# -------------------------------
try:
    num_samples = int(input("Enter number of images to capture (e.g. 100, 200, 300): "))
except ValueError:
    num_samples = 100
    print("⚠️ Invalid input. Defaulting to 100 images.")

# -------------------------------
# Initialize webcam
# -------------------------------
cam = cv2.VideoCapture(0)
if not cam.isOpened():
    print("❌ Error: Could not access the webcam.")
    exit()

# Load Haar cascade for face detection
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

count = 0
print(f"\n📸 Starting image capture for '{name}'... Press ESC to stop early.\n")

# -------------------------------
# Capture Loop
# -------------------------------
while True:
    ret, frame = cam.read()
    if not ret:
        print("⚠️ Frame not captured. Exiting...")
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=5)

    for (x, y, w, h) in faces:
        count += 1
        roi = gray[y:y+h, x:x+w]

        # Save each image as <name>_<count>.jpg inside person's folder
        file_path = os.path.join(person_dir, f"{name}_{count}.jpg")
        cv2.imwrite(file_path, roi)

        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
        cv2.putText(frame, f"Image {count}/{num_samples}", (x, y-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)


        # Small delay between captures
        cv2.waitKey(100)

    cv2.imshow("Capturing Faces", frame)

    # ESC key to stop manually
    if cv2.waitKey(1) & 0xFF == 27:
        print("🛑 Capture stopped by user.")
        break

    # Stop automatically when desired number of samples is reached
    if count >= num_samples:
        print("✅ Finished capturing images.")
        break

# -------------------------------
# Cleanup
# -------------------------------
cam.release()
cv2.destroyAllWindows()
print(f"\n📁 {count} images saved to '{person_dir}'")

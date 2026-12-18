
import cv2
import torch
import pandas as pd
import os

from PIL import Image
from transformers import AutoImageProcessor, AutoModelForImageClassification

# -------------------------------
# 1. Configuration
# -------------------------------

VIDEO_PATH = "data/videos/customer_call.mp4"
OUTPUT_PATH = "outputs/facial/facial_predictions.csv"

MODEL_NAME = "trpakov/vit-face-expression"

os.makedirs("outputs/facial", exist_ok=True)

# -------------------------------
# 2. Select device
# -------------------------------

if torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
else:
    DEVICE = torch.device("cpu")

print("Using device:", DEVICE)

# -------------------------------
# 3. Load pretrained model
# -------------------------------

print("Loading facial emotion model...")

processor = AutoImageProcessor.from_pretrained(MODEL_NAME)

model = AutoModelForImageClassification.from_pretrained(
    MODEL_NAME
)

model.to(DEVICE)
model.eval()

print("Facial model loaded successfully!")

# -------------------------------
# 4. Load face detector
# -------------------------------

face_detector = cv2.CascadeClassifier(
    cv2.data.haarcascades +
    "haarcascade_frontalface_default.xml"
)

if face_detector.empty():
    raise RuntimeError("Could not load face detector.")

# -------------------------------
# 5. Open video
# -------------------------------

cap = cv2.VideoCapture(VIDEO_PATH)

if not cap.isOpened():
    raise FileNotFoundError(
        f"Cannot open video: {VIDEO_PATH}"
    )

fps = cap.get(cv2.CAP_PROP_FPS)

if not fps or fps <= 0:
    raise ValueError("Invalid video FPS.")

frame_interval = max(1, int(fps))

results = []
frame_number = 0

print("Starting facial emotion analysis...")

# -------------------------------
# 6. Process frames
# -------------------------------

while True:

    ret, frame = cap.read()

    if not ret:
        break

    # Process one frame per second
    if frame_number % frame_interval != 0:
        frame_number += 1
        continue

    timestamp = frame_number / fps

    gray = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2GRAY
    )

    faces = face_detector.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(50, 50)
    )

    if len(faces) == 0:

        results.append({
            "timestamp": timestamp,
            "emotion": "no_face",
            "confidence": 0.0
        })

    else:

        # Select largest detected face
        x, y, w, h = max(
            faces,
            key=lambda face: face[2] * face[3]
        )

        face = frame[y:y+h, x:x+w]

        face_rgb = cv2.cvtColor(
            face,
            cv2.COLOR_BGR2RGB
        )

        image = Image.fromarray(face_rgb)

        inputs = processor(
            images=image,
            return_tensors="pt"
        )

        inputs = {
            key: value.to(DEVICE)
            for key, value in inputs.items()
        }

        with torch.inference_mode():

            outputs = model(**inputs)

            probabilities = torch.softmax(
                outputs.logits,
                dim=-1
            )

            confidence, prediction = (
                probabilities.max(dim=-1)
            )

        emotion = model.config.id2label[
            prediction.item()
        ]

        confidence = confidence.item()

        results.append({
            "timestamp": timestamp,
            "emotion": emotion,
            "confidence": confidence
        })

        print(
            f"{timestamp:.2f}s | "
            f"{emotion} | "
            f"{confidence:.3f}"
        )

    frame_number += 1

# -------------------------------
# 7. Save results
# -------------------------------

cap.release()

df = pd.DataFrame(results)

df.to_csv(
    OUTPUT_PATH,
    index=False
)

print("\nFacial emotion analysis completed!")

print(df.head(10))

print("\nSaved:", OUTPUT_PATH)


import os
import numpy as np
import pandas as pd
import soundfile as sf
import librosa
import torch

from speechbrain.inference.interfaces import foreign_class

# -------------------------------
# 1. Configuration
# -------------------------------

AUDIO_PATH = "data/audio/customer_call.wav"

OUTPUT_PATH = "outputs/speech/speech_predictions.csv"

MODEL_SOURCE = (
    "speechbrain/emotion-recognition-wav2vec2-IEMOCAP"
)

os.makedirs("outputs/speech", exist_ok=True)

# -------------------------------
# 2. Select device
# -------------------------------

if torch.backends.mps.is_available():
    DEVICE = "mps"
else:
    DEVICE = "cpu"

print("Using device:", DEVICE)

# -------------------------------
# 3. Load pretrained model
# -------------------------------

print("Loading SpeechBrain model...")

classifier = foreign_class(
    source=MODEL_SOURCE,
    pymodule_file="custom_interface.py",
    classname="CustomEncoderWav2vec2Classifier",
    run_opts={"device": DEVICE}
)

print("Speech emotion model loaded!")

# -------------------------------
# 4. Load audio
# -------------------------------

audio, sample_rate = sf.read(AUDIO_PATH)

# Convert stereo to mono
if audio.ndim > 1:
    audio = np.mean(audio, axis=1)

# Resample if required
if sample_rate != 16000:

    audio = librosa.resample(
        audio.astype(np.float32),
        orig_sr=sample_rate,
        target_sr=16000
    )

    sample_rate = 16000

audio = audio.astype(np.float32)

# -------------------------------
# 5. Divide audio into chunks
# -------------------------------

chunk_duration = 4

chunk_samples = chunk_duration * sample_rate

results = []

print("Starting speech emotion analysis...")

for start in range(0, len(audio), chunk_samples):

    end = min(
        start + chunk_samples,
        len(audio)
    )

    chunk = audio[start:end]

    # Skip very short segments
    if len(chunk) < sample_rate * 1.5:
        continue

    start_time = start / sample_rate

    end_time = end / sample_rate

    temp_path = "data/audio/temp_chunk.wav"

    sf.write(
        temp_path,
        chunk,
        sample_rate
    )

    # -------------------------------
    # 6. Predict emotion
    # -------------------------------

    out_prob, score, index, text_lab = (
        classifier.classify_file(temp_path)
    )

    # Extract predicted label
    if isinstance(text_lab, (list, tuple)):
        emotion = str(text_lab[0])
    else:
        emotion = str(text_lab)

    confidence = float(
        torch.as_tensor(score).reshape(-1)[0].item()
    )

    results.append({

        "start_time": start_time,

        "end_time": end_time,

        "emotion": emotion,

        "confidence": confidence

    })

    print(
        f"{start_time:.2f}s - {end_time:.2f}s | "
        f"{emotion} | {confidence:.3f}"
    )

# -------------------------------
# 7. Save results
# -------------------------------

if os.path.exists("data/audio/temp_chunk.wav"):
    os.remove("data/audio/temp_chunk.wav")

df = pd.DataFrame(results)

df.to_csv(
    OUTPUT_PATH,
    index=False
)

print("\nSpeech emotion analysis completed!")

print(df.head(10))

print("\nSaved:", OUTPUT_PATH)

import torch
import cv2
import librosa
import streamlit
import transformers
import networkx
import shutil
import speechbrain
import torch_geometric
import langgraph.graph
import whisper

print("PyTorch:", torch.__version__)
print("Apple Metal available:", torch.backends.mps.is_available())
print("OpenCV:", cv2.__version__)
print("Librosa:", librosa.__version__)

print("PyTorch Geometric:", torch_geometric.__version__)
if not shutil.which("ffmpeg"):
    raise SystemExit("ffmpeg is required for decoding recordings.")
print("Environment ready!")

"""
Run this script to verify your MiDaS model is working correctly.
Usage: python verify_midas.py
"""
import os, sys
import numpy as np

MODEL_PATH = os.path.join(os.path.dirname(__file__), "models", "model-small.onnx")

print("=" * 50)
print("MiDaS Model Verification")
print("=" * 50)

# Step 1: File check
if not os.path.exists(MODEL_PATH):
    print(f"ERROR: Model not found at {MODEL_PATH}")
    sys.exit(1)

size_mb = os.path.getsize(MODEL_PATH) / 1024 / 1024
print(f"File found: {size_mb:.1f} MB")

if size_mb < 10:
    print("ERROR: File is too small — download may have been corrupted or incomplete.")
    print("Re-download from: https://github.com/isl-org/MiDaS/releases/download/v2_1/model-small.onnx")
    sys.exit(1)
print("File size: OK")

# Step 2: ONNX load
try:
    import onnxruntime as ort
    session = ort.InferenceSession(MODEL_PATH, providers=["CPUExecutionProvider"])
    inp = session.get_inputs()[0]
    print(f"Model loaded. Input: {inp.name} {inp.shape} {inp.type}")
except Exception as e:
    print(f"ERROR loading model: {e}")
    sys.exit(1)

# Step 3: Inference test
try:
    import cv2
    dummy_frame = np.random.randint(50, 200, (480, 640, 3), dtype=np.uint8)
    img = cv2.cvtColor(dummy_frame, cv2.COLOR_BGR2RGB).astype(np.float32)
    img = cv2.resize(img, (256, 256))
    mean = np.array([0.485, 0.456, 0.406])
    std  = np.array([0.229, 0.224, 0.225])
    img = (img / 255.0 - mean) / std
    img = img.transpose(2, 0, 1)[None].astype(np.float32)
    result = session.run(None, {inp.name: img})
    out = result[0][0]
    print(f"Inference output shape: {out.shape}, range: {out.min():.2f} - {out.max():.2f}")
    print()
    print("MiDaS is working correctly!")
    print("Restart server.py — it will auto-detect and use MiDaS.")
except Exception as e:
    print(f"ERROR during inference: {e}")
    sys.exit(1)
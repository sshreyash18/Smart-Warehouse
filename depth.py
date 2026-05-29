"""
Depth estimation module for SmartWarehouse.
Uses MiDaS ONNX if model-small.onnx is present, otherwise falls back to
a multi-cue OpenCV estimator (sharpness + local contrast + vertical prior).
"""
import os
import numpy as np
import cv2

ONNX_MODEL_PATH = os.path.join(os.path.dirname(__file__), "models", "model-small.onnx")

class DepthEstimator:
    def __init__(self):
        self.mode = "opencv"
        self.session = None
        self._try_load_midas()

    def _try_load_midas(self):
        if not os.path.exists(ONNX_MODEL_PATH):
            print("[Depth] MiDaS model not found — using OpenCV estimator")
            print(f"[Depth] To enable MiDaS, download model-small.onnx to: {ONNX_MODEL_PATH}")
            print("[Depth] Download: https://github.com/isl-org/MiDaS/releases/download/v2_1/model-small.onnx")
            return
        try:
            import onnxruntime as ort
            self.session = ort.InferenceSession(ONNX_MODEL_PATH, providers=["CPUExecutionProvider"])
            self.input_name = self.session.get_inputs()[0].name
            self.mode = "midas"
            print("[Depth] MiDaS ONNX loaded OK")
        except Exception as e:
            print(f"[Depth] MiDaS load failed ({e}) — using OpenCV estimator")

    def estimate(self, frame, out_w=160, out_h=90):
        """Returns a float32 depth map (0=far, 1=near) at out_w x out_h."""
        if self.mode == "midas":
            return self._midas(frame, out_w, out_h)
        return self._opencv(frame, out_w, out_h)

    def _midas(self, frame, out_w, out_h):
        img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB).astype(np.float32)
        img = cv2.resize(img, (256, 256))
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std  = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        img = (img / 255.0 - mean) / std
        img = img.transpose(2, 0, 1)[None]
        out = self.session.run(None, {self.input_name: img})[0][0]
        # MiDaS outputs inverse depth (larger = closer) — normalise to 0-1
        out = cv2.resize(out, (out_w, out_h))
        mn, mx = out.min(), out.max()
        if mx - mn > 1e-5:
            out = (out - mn) / (mx - mn)
        return out.astype(np.float32)

    def _opencv(self, frame, out_w, out_h):
        h, w = frame.shape[:2]
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32)

        # Cue 1: sharpness via Laplacian (focused = near)
        blur5 = cv2.GaussianBlur(gray, (5, 5), 0)
        lap   = cv2.Laplacian(blur5, cv2.CV_32F)
        sharp = cv2.GaussianBlur(np.abs(lap), (41, 41), 0)
        sharp = cv2.normalize(sharp, None, 0, 1, cv2.NORM_MINMAX)

        # Cue 2: local RMS contrast (texture = near)
        g15   = cv2.GaussianBlur(gray, (21, 21), 0)
        g2_15 = cv2.GaussianBlur(gray ** 2, (21, 21), 0)
        var   = np.maximum(g2_15 - g15 ** 2, 0)
        contrast = cv2.normalize(np.sqrt(var), None, 0, 1, cv2.NORM_MINMAX)

        # Cue 3: vertical prior (bottom of frame = closer for a desk scene)
        y_ramp = np.tile(np.linspace(0, 1, h, dtype=np.float32)[:, None], (1, w))

        depth = 0.45 * sharp + 0.35 * contrast + 0.20 * y_ramp
        depth = cv2.normalize(depth, None, 0, 1, cv2.NORM_MINMAX)
        depth = cv2.GaussianBlur(depth, (15, 15), 0)
        depth = cv2.resize(depth, (out_w, out_h))
        return depth.astype(np.float32)

    def to_colormap(self, depth_f32, w=320, h=180):
        """Return a JPEG-quality colormap image (bytes base64-ready)."""
        d8 = (depth_f32 * 255).astype(np.uint8)
        colored = cv2.applyColorMap(d8, cv2.COLORMAP_INFERNO)
        colored = cv2.resize(colored, (w, h))
        _, buf = cv2.imencode(".jpg", colored, [cv2.IMWRITE_JPEG_QUALITY, 75])
        return buf
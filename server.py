"""
Smart Warehouse Tracker - Backend Server
Webcam-based barcode detection with zone tracking
"""
import asyncio
import base64
import json
import time
import threading
from collections import defaultdict
from datetime import datetime
from typing import Dict, List, Optional

import cv2
import numpy as np
import math
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
import uvicorn

try:
    from pyzbar import pyzbar
    BARCODE_AVAILABLE = True
except ImportError:
    BARCODE_AVAILABLE = False
    print("Warning: pyzbar not available")

# ── Config ──────────────────────────────────────────────────────────────────
CAMERA_INDEX = 0
FRAME_WIDTH = 1280
FRAME_HEIGHT = 720
FPS_TARGET = 15

# ── Proximity / Distance Config ──────────────────────────────────────────────
# Physical size of the printed QR code in cm (measure your actual printout)
QR_REAL_SIZE_CM = 8.0
# Camera focal length in pixels — calibrated via: focal_px = (pixel_w * known_dist_cm) / QR_REAL_SIZE_CM
# Run with CALIBRATE=True once to auto-estimate from first detection at ~50cm
FOCAL_LENGTH_PX = None   # auto-calibrated on first detection
CALIBRATE_DIST_CM = 50.0 # place QR ~50cm from camera on first run for auto-cal

# Proximity alert threshold in cm — alert fires when two items are closer than this
PROXIMITY_THRESHOLD_CM = 30.0

# Zone definitions: divide frame into named zones
# Format: { zone_id: { "name": str, "x_range": (0.0-1.0), "y_range": (0.0-1.0), "color": BGR } }
ZONES = {
    "ZONE-A": {
        "name": "Zone A (Left)",
        "x_range": (0.0, 0.5),
        "y_range": (0.0, 1.0),
        "color": (255, 100, 50),   # Blue-ish
        "hex": "#3264FF",
        "label_pos": (0.05, 0.05),
    },
    "ZONE-B": {
        "name": "Zone B (Right)",
        "x_range": (0.5, 1.0),
        "y_range": (0.0, 1.0),
        "color": (50, 200, 100),   # Green-ish
        "hex": "#32C864",
        "label_pos": (0.55, 0.05),
    },
}

# Item catalog
ITEM_CATALOG = {
    "ITEM-001": {"name": "Laptop",   "sku": "LAP-001", "icon": "💻"},
    "ITEM-002": {"name": "Monitor",  "sku": "MON-002", "icon": "🖥️"},
    "ITEM-003": {"name": "Keyboard", "sku": "KBD-003", "icon": "⌨️"},
    "ITEM-004": {"name": "Mouse",    "sku": "MSE-004", "icon": "🖱️"},
    "ITEM-005": {"name": "Headset",  "sku": "HST-005", "icon": "🎧"},
}

# ── Distance / Proximity ────────────────────────────────────────────────────
_focal_px_calibrated = None   # module-level so CameraWorker and state share it

def estimate_focal_length(pixel_width: float, known_dist_cm: float, real_size_cm: float) -> float:
    return (pixel_width * known_dist_cm) / real_size_cm

def metric_distance_cm(pixel_width: float, real_size_cm: float, focal_px: float) -> float:
    if pixel_width <= 0 or focal_px is None or focal_px <= 0:
        return None
    return (real_size_cm * focal_px) / pixel_width

def inter_item_distance_cm(item_a: dict, item_b: dict, frame_w: int, frame_h: int) -> float:
    """
    3D distance between two items using their camera distances and angular separation.
    Uses law of cosines: c² = a² + b² - 2ab·cos(θ)
    θ = angle between the two direction vectors from camera to each item.
    """
    da = item_a.get("distance_cm")
    db = item_b.get("distance_cm")
    if da is None or db is None:
        return None
    # Angular separation from pixel positions
    cx_a = item_a["bbox"]["cx"]  # normalised 0-1
    cy_a = item_a["bbox"]["cy"]
    cx_b = item_b["bbox"]["cx"]
    cy_b = item_b["bbox"]["cy"]
    # Approximate FOV: typical webcam ~60° horizontal → focal_px ~ frame_w / (2*tan(30°))
    fov_h = math.radians(60)
    fov_v = math.radians(45)
    ax = (cx_a - 0.5) * fov_h
    ay = (cy_a - 0.5) * fov_v
    bx = (cx_b - 0.5) * fov_h
    by = (cy_b - 0.5) * fov_v
    # Direction vectors
    va = (math.sin(ax)*math.cos(ay), math.sin(ay), math.cos(ax)*math.cos(ay))
    vb = (math.sin(bx)*math.cos(by), math.sin(by), math.cos(bx)*math.cos(by))
    dot = sum(va[i]*vb[i] for i in range(3))
    dot = max(-1.0, min(1.0, dot))
    theta = math.acos(dot)
    # Law of cosines
    dist = math.sqrt(da**2 + db**2 - 2*da*db*math.cos(theta))
    return round(dist, 1)

# ── State ────────────────────────────────────────────────────────────────────
class WarehouseState:
    def __init__(self):
        self.items: Dict[str, dict] = {}          # item_id -> current state
        self.movement_log: List[dict] = []         # chronological events
        self.zone_items: Dict[str, set] = defaultdict(set)
        self.lock = threading.Lock()
        self.last_seen_raw: Dict[str, float] = {}  # for debouncing

    def get_zone_for_point(self, cx_norm: float, cy_norm: float) -> Optional[str]:
        for zone_id, zone in ZONES.items():
            x0, x1 = zone["x_range"]
            y0, y1 = zone["y_range"]
            if x0 <= cx_norm < x1 and y0 <= cy_norm < y1:
                return zone_id
        return None

    def update_item(self, item_id: str, zone_id: str, bbox: dict) -> Optional[dict]:
        """Update item location. Returns event dict if zone changed, else None."""
        now = time.time()
        # Debounce: ignore repeated detections of same item in same zone within 1.5s
        debounce_key = f"{item_id}:{zone_id}"
        if now - self.last_seen_raw.get(debounce_key, 0) < 1.5:
            # Still update last_seen time
            with self.lock:
                if item_id in self.items:
                    self.items[item_id]["last_seen"] = datetime.now().isoformat()
            return None
        self.last_seen_raw[debounce_key] = now

        with self.lock:
            prev = self.items.get(item_id)
            prev_zone = prev["zone"] if prev else None
            ts = datetime.now().isoformat()

            catalog = ITEM_CATALOG.get(item_id, {"name": item_id, "sku": "UNKNOWN", "icon": "📦"})
            self.items[item_id] = {
                "id": item_id,
                "name": catalog["name"],
                "sku": catalog["sku"],
                "icon": catalog["icon"],
                "zone": zone_id,
                "zone_name": ZONES[zone_id]["name"],
                "last_seen": ts,
                "bbox": bbox,
            }
            # Update zone membership
            for zid in list(self.zone_items.keys()):
                self.zone_items[zid].discard(item_id)
            self.zone_items[zone_id].add(item_id)

            if prev_zone != zone_id:
                event = {
                    "type": "movement" if prev_zone else "first_seen",
                    "item_id": item_id,
                    "item_name": catalog["name"],
                    "icon": catalog["icon"],
                    "from_zone": prev_zone,
                    "from_zone_name": ZONES[prev_zone]["name"] if prev_zone else None,
                    "to_zone": zone_id,
                    "to_zone_name": ZONES[zone_id]["name"],
                    "timestamp": ts,
                }
                self.movement_log.insert(0, event)
                self.movement_log = self.movement_log[:200]  # keep last 200
                return event
        return None

    def snapshot(self) -> dict:
        with self.lock:
            return {
                "items": list(self.items.values()),
                "zones": {
                    zid: {
                        "id": zid,
                        "name": z["name"],
                        "hex": z["hex"],
                        "item_count": len(self.zone_items[zid]),
                        "items": [
                            self.items[iid] for iid in self.zone_items[zid]
                            if iid in self.items
                        ],
                    }
                    for zid, z in ZONES.items()
                },
                "movement_log": self.movement_log[:50],
                "total_items": len(self.items),
                "zones_config": {
                    zid: {"name": z["name"], "hex": z["hex"], "x_range": z["x_range"], "y_range": z["y_range"]}
                    for zid, z in ZONES.items()
                },
            }


state = WarehouseState()

# ── Camera + Detection Thread ────────────────────────────────────────────────
class CameraWorker:
    def __init__(self):
        self.cap = None
        self.running = False
        self.latest_frame_b64: Optional[str] = None
        self.latest_detections = []
        self.fps_actual = 0
        self.depth_frame_b64: Optional[str] = None
        self.depth_array_b64: Optional[str] = None
        self._thread = None
        self.lock = threading.Lock()
        self._frame_count = 0
        import sys as _sys, os as _os
        _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
        from depth import DepthEstimator
        self.depth_est = DepthEstimator()
        self._last_depth = None

    def start(self):
        self.cap = cv2.VideoCapture(CAMERA_INDEX)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
        self.cap.set(cv2.CAP_PROP_FPS, FPS_TARGET)
        self.running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self):
        self.running = False
        if self.cap:
            self.cap.release()

    def _loop(self):
        prev_time = time.time()
        frame_count = 0
        while self.running:
            ret, frame = self.cap.read()
            if not ret:
                time.sleep(0.05)
                continue

            h, w = frame.shape[:2]
            detections = []

            if BARCODE_AVAILABLE:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                barcodes = pyzbar.decode(gray)
                for bc in barcodes:
                    data = bc.data.decode("utf-8")
                    pts = bc.polygon
                    if len(pts) >= 4:
                        pts_arr = np.array([(p.x, p.y) for p in pts], dtype=np.int32)
                        x, y, bw, bh = cv2.boundingRect(pts_arr)
                        cx_norm = (x + bw / 2) / w
                        cy_norm = (y + bh / 2) / h
                        zone_id = state.get_zone_for_point(cx_norm, cy_norm)
                        if zone_id:
                            bbox = {"x": x, "y": y, "w": bw, "h": bh, "cx": cx_norm, "cy": cy_norm, "pw": bw, "ph": bh}

                            # ── Metric distance from camera ──
                            global _focal_px_calibrated
                            if _focal_px_calibrated is None and bw > 10:
                                _focal_px_calibrated = estimate_focal_length(bw, CALIBRATE_DIST_CM, QR_REAL_SIZE_CM)
                                print(f"[Distance] Focal length auto-calibrated: {_focal_px_calibrated:.1f}px (hold QR at {CALIBRATE_DIST_CM}cm)")
                            dist_cm = metric_distance_cm(bw, QR_REAL_SIZE_CM, _focal_px_calibrated)
                            bbox["dist_cm"] = round(dist_cm, 1) if dist_cm else None

                            event = state.update_item(data, zone_id, bbox)
                            detections.append({
                                "id": data,
                                "zone": zone_id,
                                "bbox": bbox,
                                "dist_cm": bbox["dist_cm"],
                                "event": event,
                            })
                            # Draw bounding box
                            color = tuple(ZONES[zone_id]["color"])
                            cv2.polylines(frame, [pts_arr], True, color, 3)
                            label = ITEM_CATALOG.get(data, {}).get("name", data)
                            dist_label = f"{dist_cm:.0f}cm" if dist_cm else "?cm"
                            cv2.rectangle(frame, (x, y - 36), (x + 240, y), color, -1)
                            cv2.putText(frame, f"{label} | {dist_label}",
                                        (x + 4, y - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.58,
                                        (255, 255, 255), 2)

            # Draw zone overlays
            overlay = frame.copy()
            for zone_id, zone in ZONES.items():
                x0 = int(zone["x_range"][0] * w)
                x1 = int(zone["x_range"][1] * w)
                y0 = int(zone["y_range"][0] * h)
                y1 = int(zone["y_range"][1] * h)
                cv2.rectangle(overlay, (x0, y0), (x1, y1), zone["color"], -1)
                lx = int(zone["label_pos"][0] * w)
                ly = int(zone["label_pos"][1] * h) + 30
                cv2.putText(frame, zone["name"], (lx, ly),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, zone["color"], 2)
            frame = cv2.addWeighted(overlay, 0.08, frame, 0.92, 0)

            # Zone divider line
            mid_x = w // 2
            cv2.line(frame, (mid_x, 0), (mid_x, h), (200, 200, 200), 2, cv2.LINE_AA)

            # FPS counter
            frame_count += 1
            if frame_count % 10 == 0:
                self.fps_actual = round(10 / (time.time() - prev_time), 1)
                prev_time = time.time()
            cv2.putText(frame, f"FPS: {self.fps_actual}", (10, h - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

            # Encode to JPEG → base64
            _, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
            b64 = base64.b64encode(buf).decode("utf-8")

            with self.lock:
                self.latest_frame_b64 = b64
                self.latest_detections = detections

            # Depth estimation every 3rd frame (keep CPU load manageable)
            self._frame_count += 1
            if self._frame_count % 3 == 0:
                self._compute_depth(frame)

            time.sleep(max(0, 1/FPS_TARGET - 0.01))

    def _compute_depth(self, frame):
        """Run depth estimator and store colormap + raw float array."""
        depth_f32 = self.depth_est.estimate(frame, out_w=160, out_h=90)
        self._last_depth = depth_f32

        # Colormap preview (for the corner thumbnail)
        buf_color = self.depth_est.to_colormap(depth_f32, w=320, h=180)
        b64_color = base64.b64encode(buf_color).decode("utf-8")

        # Raw float32 array as base64 (for Three.js vertex displacement)
        # Shape: (90, 160) -> flat float32 -> base64
        flat = depth_f32.flatten().astype(np.float32)
        b64_arr = base64.b64encode(flat.tobytes()).decode("utf-8")

        with self.lock:
            self.depth_frame_b64 = b64_color
            self.depth_array_b64 = b64_arr

    def get_frame(self):
        with self.lock:
            return self.latest_frame_b64, self.latest_detections, self.depth_frame_b64, self.depth_array_b64


camera = CameraWorker()

# ── FastAPI App ──────────────────────────────────────────────────────────────
app = FastAPI(title="Smart Warehouse Tracker")

# Resolve static dir relative to this file — works on Windows and Linux
import os as _os
_STATIC_DIR = _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "static")
_os.makedirs(_STATIC_DIR, exist_ok=True)
app.mount("/static", StaticFiles(directory=_STATIC_DIR), name="static")

connected_ws: List[WebSocket] = []

@app.on_event("startup")
async def startup():
    camera.start()
    asyncio.create_task(broadcast_loop())

@app.on_event("shutdown")
async def shutdown():
    camera.stop()

async def broadcast_loop():
    """Push camera frames + state to all connected WebSocket clients."""
    last_event_count = 0
    while True:
        frame_b64, detections, depth_b64, depth_arr_b64 = camera.get_frame()
        if frame_b64 and connected_ws:
            snap = state.snapshot()

            # ── Proximity pairs ──────────────────────────────────────────
            items_with_dist = [i for i in snap["items"] if i.get("bbox", {}).get("dist_cm")]
            proximity_pairs = []
            for i in range(len(items_with_dist)):
                for j in range(i + 1, len(items_with_dist)):
                    a, b = items_with_dist[i], items_with_dist[j]
                    # Also update distance_cm in item from bbox
                    a["distance_cm"] = a["bbox"].get("dist_cm")
                    b["distance_cm"] = b["bbox"].get("dist_cm")
                    d = inter_item_distance_cm(a, b, FRAME_WIDTH, FRAME_HEIGHT)
                    if d is not None:
                        proximity_pairs.append({
                            "a": a["id"], "a_name": a["name"], "a_icon": a["icon"],
                            "b": b["id"], "b_name": b["name"], "b_icon": b["icon"],
                            "distance_cm": d,
                            "alert": d < PROXIMITY_THRESHOLD_CM,
                        })

            msg = json.dumps({
                "type": "frame",
                "frame": frame_b64,
                "depth": depth_b64,
                "depthArray": depth_arr_b64,
                "depthW": 160,
                "depthH": 90,
                "depthMode": camera.depth_est.mode,
                "proximityThreshold": PROXIMITY_THRESHOLD_CM,
                "proximityPairs": proximity_pairs,
                "detections": [
                    {"id": d["id"], "zone": d["zone"],
                     "dist_cm": d.get("dist_cm"), "has_event": d["event"] is not None}
                    for d in detections
                ],
                "state": snap,
            })
            dead = []
            for ws in connected_ws:
                try:
                    await ws.send_text(msg)
                except Exception:
                    dead.append(ws)
            for ws in dead:
                connected_ws.remove(ws)
        await asyncio.sleep(1 / FPS_TARGET)

@app.websocket("/ws")
async def websocket_endpoint(ws: WebSocket):
    await ws.accept()
    connected_ws.append(ws)
    # Send initial state
    await ws.send_text(json.dumps({"type": "init", "state": state.snapshot()}))
    try:
        while True:
            data = await ws.receive_text()
            msg = json.loads(data)
            # Handle zone reconfiguration
            if msg.get("type") == "set_zones":
                pass  # TODO: dynamic zone reconfiguration
    except WebSocketDisconnect:
        if ws in connected_ws:
            connected_ws.remove(ws)

@app.get("/api/state")
async def get_state():
    return JSONResponse(state.snapshot())

@app.get("/api/log")
async def get_log():
    return JSONResponse({"log": state.movement_log})

@app.get("/api/items/{item_id}")
async def get_item(item_id: str):
    with state.lock:
        item = state.items.get(item_id)
    if not item:
        return JSONResponse({"error": "not found"}, status_code=404)
    return JSONResponse(item)

@app.get("/")
async def root():
    with open(_os.path.join(_STATIC_DIR, "index.html"), encoding="utf-8") as f:
        return HTMLResponse(f.read())

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8765, log_level="info")
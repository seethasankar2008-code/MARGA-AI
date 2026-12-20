# SIGHTLINE — Predictive Road Safety & Dynamic Speed-Risk Intelligence

**Road Safety Innovation Challenge 2027 · Theme 1: Safer Speeds on Rural Roads and Highways**

> **Core Principle:** A posted speed limit does not automatically mean that the same speed is safe under every road condition.

SIGHTLINE is a genuine, camera-first engineering prototype that combines real computer vision, geometric road-corridor & visibility analysis, monocular pinhole sight-distance estimation, transparent SI-unit stopping-distance physics, real browser GPS integration, cooldown-gated audio/visual warnings, and persistent Road Hazard Memory — with **zero fabricated detections, zero fake speeds, and zero invented accuracy claims**.

---

## Project Structure

```
sightline/
├── backend/
│   ├── app/
│   │   ├── main.py          # FastAPI REST + WebSocket server
│   │   ├── detector.py      # Real Ultralytics YOLO inference wrapper
│   │   ├── geometry.py      # OpenCV lane/corridor/curvature/visibility + pinhole sight distance
│   │   ├── physics.py       # SI-unit stopping distance & curve lateral-accel risk engine
│   │   ├── warnings.py      # Cooldown-gated warning engine
│   │   ├── database.py      # Persistent SQLite Road Hazard Memory + infrastructure recommendations
│   │   └── schemas.py       # Typed Pydantic v2 contracts
│   ├── eval/
│   │   ├── evaluate.py      # Reproducible Precision/Recall/F1/MAE benchmark script
│   │   └── README.md        # Label schema & public dataset credits
│   ├── tests/               # Pytest unit tests for physics, geometry, refusal & DB deduplication
│   └── requirements.txt
├── frontend/
│   ├── src/
│   │   ├── App.tsx
│   │   ├── components/      # 6 views + native modal dialog + RiskBadge
│   │   ├── hooks/           # useGeolocation (real watchPosition + jitter-gated speed)
│   │   └── lib/             # api.ts, audio.ts, physics.ts, edgeDetector.ts (TF.js COCO-SSD)
│   └── package.json
└── docs/
    └── ARCHITECTURE.md      # Full architecture, model selection & prior-art review
```

---

## Quick Start (Local Reproducible Setup)

### 1. Start the Python AI Backend (FastAPI + YOLO + OpenCV)

```bash
cd backend
python -m pip install -r requirements.txt
# Optional: configure model weights (default: yolov8n.pt, auto-downloaded on first run)
# set SIGHTLINE_YOLO_MODEL=yolo11n.pt
python -m uvicorn app.main:app --host 127.0.0.1 --port 8001 --reload
```

Verify backend health: `http://127.0.0.1:8001/api/health`

Interactive API docs: `http://127.0.0.1:8001/docs`

### 2. Start the React + Vite Frontend

```bash
cd frontend
npm install
npm run dev
```

Open `http://localhost:5173` (Vite proxies `/api` and `/ws` directly to `http://127.0.0.1:8001`).

> **Note:** On HTTPS deployments (e.g., Vercel frontend without a Python server running), SIGHTLINE lets you explicitly select **In-Browser TF.js COCO-SSD (real weights)** so genuine live camera ML inference still works in the browser.

### 3. Run Backend Tests

```bash
cd backend
python -m pytest -v
```

### 4. Type-check & Build Frontend

```bash
cd frontend
npm run typecheck
npm run build
```

---

## Deployment Architecture

- **Frontend (Static / Vercel):** Deploy `frontend/` with build command `npm run build` and output `dist`. Set `VITE_API_BASE_URL=https://<your-python-backend>` when connected to a hosted Python API.
- **Backend (Python Host — Render / Railway / Fly.io / Cloud VM):** Run `uvicorn app.main:app --host 0.0.0.0 --port $PORT` with persistent volume storage for `SIGHTLINE_DB_PATH` (or swap to PostgreSQL/Supabase in production).
- **HTTPS Requirement:** Browsers enforce HTTPS (or `localhost`) for `navigator.mediaDevices.getUserMedia()` and `navigator.geolocation.watchPosition()`.

---

## Data Authenticity Guarantees

1. **No fake detections:** Bounding boxes come strictly from Ultralytics YOLO (`yolov8n.pt`) or TF.js COCO-SSD (`lite_mobilenet_v2`) weights.
2. **No fake distances:** Setting camera calibration to `Uncalibrated` suppresses all distance numbers and displays `"Distance unavailable"`.
3. **No fake speed or GPS:** Missing GPS displays `"Vehicle speed unavailable"`. Manual speed entry is strictly labelled as a bench-testing input.
4. **Honest epistemic separation:** Every output separates Tier A (ML-detected), Tier B (geometric CV), Tier C (estimated depth/visibility), and Tier D (undeterminable — e.g. pavement friction, potholes, blind-curve occlusions).
5. **No fake map markers:** The hazard map starts empty until real observations are saved via GPS.
6. **No invented accuracy claims:** Metrics reflect only real processed frames or an executed `backend/eval/evaluate.py` run.

---

## Credits & Acknowledgements

- **Ultralytics YOLO** (`yolov8n.pt` / `yolo11n.pt`) — AGPL-3.0
- **TensorFlow.js & COCO-SSD** (`lite_mobilenet_v2`) — Apache-2.0
- **OpenCV, FastAPI, Pydantic, NumPy**
- **Leaflet & OpenStreetMap** (`© OpenStreetMap contributors`)
- **Evaluation Datasets Referenced:** BDD100K, KITTI, TuSimple, IDD (IIIT Hyderabad)

---

## Pretrained Object-Detection Model (Milestone 1)

| Engine | Model Weights | Source | License | Notes |
|---|---|---|---|---|
| **Backend Default (Active)** | `object_detection_yolox_2022nov.onnx` (34.2 MB, SHA-256: `C5C2D13E59AE883E6AF3B45DAEA64AF4833A4951C92D116EC270D9DDBE998063`) | [opencv/opencv_zoo](https://huggingface.co/opencv/opencv_zoo) (`models/object_detection_yolox/`, Megvii YOLOX-S COCO pretrained) | **Apache-2.0** | Runs natively via `cv2.dnn.readNetFromONNX()` with zero PyTorch DLL dependency; ~282 ms CPU (~3.5 FPS) |
| **Backend Optional** | `yolov8n.pt` / `yolo11n.pt` (`SIGHTLINE_DETECTOR_BACKEND=ultralytics`) | Ultralytics | AGPL-3.0 | For Linux/Docker/GPU hosts with PyTorch |
| **Browser Edge Fallback** | `coco-ssd` (`lite_mobilenet_v2`) | TensorFlow.js | Apache-2.0 | Genuine client-side inference when backend is offline |

> **Dataset References:** External evaluation supports labelled frames derived from **BDD100K** (`https://github.com/bdd100k/bdd100k.git`), **KITTI Raw Data** (10 Hz synced/rectified color stereo, GPS/IMU, calibration, 3D tracklets; [Geiger et al., IJRR 2013](https://www.cvlibs.net/publications/Geiger2013IJRR.pdf)), **TuSimple**, and **IDD**. No model training is performed in Milestone 1.

---

## Troubleshooting & Host Environment Notes

- **Windows Application Control / WDAC blocking native binaries:** On locked-down Windows machines, `torch`'s `_C.pyd` or Rollup's native `.node` addon may be blocked by policy.
  - **Frontend:** `frontend/package.json` includes an official `"overrides": { "rollup": "npm:@rollup/wasm-node@^4.24.0" }` entry so `npm run build` works without native Rollup addons.
  - **Backend ML vs Browser Edge:** If the Python backend reports `model_loaded: false` because PyTorch's native DLL is blocked on the host, SIGHTLINE surfaces the exact error honestly and never fabricates detections. You can switch the UI dropdown to **In-Browser TF.js COCO-SSD (real weights)** to run genuine ML object detection directly in the browser via pure JS/WebGL/WASM. On Linux/Docker/cloud GPU/standard dev machines, `ultralytics` + `yolov8n.pt` loads and runs server-side automatically.
- **No `pip.exe` wrapper permission:** Run `python -m pip ...` instead of bare `pip`.

---

## Disclaimer

SIGHTLINE is an open research prototype created for the Road Safety Innovation Challenge 2027. It is **not** a road-certified ADAS or autonomous braking system, cannot detect hazards occluded behind curves or crests, and does not guarantee accident prevention.

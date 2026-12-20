# SIGHTLINE — System Architecture, Model Selection & Prior-Art Review

## 1. Mission & Core Principle

**SIGHTLINE** addresses *Road Safety Innovation Challenge 2027 — Theme 1: Safer Speeds on Rural Roads and Highways*.

> **Core Principle:** A posted speed limit does not automatically mean that the same speed is safe under every road condition.

SIGHTLINE is a **camera-first predictive road-safety system** combining:
1. Real-time object detection from live camera input (or explicitly separated user-uploaded recorded video).
2. Classical OpenCV road-geometry, visible-corridor, lane-boundary, and visibility estimation.
3. Transparent pinhole-camera / road-plane sight-distance estimation with explicit calibration status and uncertainty bounds.
4. Physics-based stopping-distance and curved-road lateral-acceleration risk assessment in SI units.
5. Real GPS velocity & coordinate integration (`navigator.geolocation.watchPosition`).
6. Deduplicated, cooldown-gated visual + speech warnings.
7. Persistent Road Hazard Memory database (SQLite default for local reproducibility, PostgreSQL / Supabase compatible via SQLAlchemy/DSN).
8. Evidence-linked Road Infrastructure Intelligence suggestions requiring human engineering verification.

---

## 2. Prior-Art Review & Differentiating Contribution

| Component | Established Technology / Prior Art | SIGHTLINE's Engineering Contribution |
|---|---|---|
| Object Detection | Ultralytics YOLO (COCO pretrained), COCO-SSD / MobileNetV2 (TF.js browser edge), BDD100K/KITTI benchmarks | Dual-engine architecture with strict provenance tagging (`yolo-backend` vs `tfjs-edge`), zero fabricated detections, honest class-scope boundaries |
| Road Geometry & Lanes | Canny/Hough lane detection, inverse perspective mapping (IPM), polynomial curve fitting (e.g., TuSimple baselines) | Explicit **four-tier epistemic classification** per output: (A) Directly detected, (B) Geometrically estimated, (C) Heuristic visibility/depth estimate, (D) Undeterminable / occluded |
| Sight Distance | Highway engineering AASHTO / IRC:73 stopping sight distance (SSD) formulas; pinhole flat-road homography | Live monocular sight-distance estimator exposing calibration state, pitch/height assumptions, uncertainty ± range, and refusing to emit fake numbers when uncalibrated or occluded |
| Speed Advisory | Static speed-limit sign warnings (ISA); OEM ADAS FCW/AEB | Transparent real-time **dynamic stopping-envelope comparison** (`d_total` vs `d_available_sight` & `d_nearest_obstacle`) plus curve lateral-acceleration cap (`v_curve = sqrt(a_lat * R)`) |
| Hazard Memory | Crowdsourced map apps (Waze, Google Maps) | Evidence-attached, deduplicated GPS hazard logging with explicit verification workflow and infrastructure-audit recommendation engine |

**Explicit Non-Claims:** SIGHTLINE is an engineering research prototype, **not** a road-certified ADAS/AEB system. It cannot see around blind curves, does not claim universal tyre friction, does not claim pothole/crack detection unless a specifically trained and validated model is loaded, and makes no guarantee of accident prevention.

---

## 3. Dual-Engine Real ML Architecture

```mermaid
flowchart LR
  subgraph Client["Frontend (React + Vite + TypeScript)"]
    CAM["Camera / Video Input\ngetUserMedia() or File"]
    GPS["Geolocation API\nwatchPosition()"]
    EDGE["Browser Edge Engine\nTF.js COCO-SSD (real weights)"]
    UI["Engineering Dashboard\n6 Views + Speech Alerts"]
  end

  subgraph Server["Backend (Python + FastAPI)"]
    WS["WebSocket /ws/analyze\n+ REST /api/*"]
    DET["Ultralytics YOLOv8n\nReal COCO weights"]
    GEO["OpenCV Road Geometry\n& Visibility Analyzer"]
    SD["Sight-Distance Engine\nPinhole + Flat-Road Model"]
    RISK["Physics Risk Engine\nSI Stopping + Curve Cap"]
    DB[("SQLite / PostgreSQL\nRoad Hazard Memory")]
  end

  CAM -->|JPEG frames| WS
  CAM -.->|Fallback when offline| EDGE
  WS --> DET
  WS --> GEO
  DET --> SD
  GEO --> SD
  SD --> RISK
  GPS -->|speed, lat, lon, acc| RISK
  RISK --> UI
  DET --> UI
  GEO --> UI
  RISK -->|verified hazards| DB
  DB --> UI
  EDGE -.-> UI
```

### Model Selection Rationale

| Engine | Model | Params / Size | Licence | Classes | Why Chosen |
|---|---|---|---|---|---|
| **Backend Primary** | `yolov8n.pt` (Ultralytics) | 3.2M (~6.2 MB) | AGPL-3.0 (research/open-source) | 80 COCO classes (person, bicycle, car, motorcycle, bus, truck, traffic light, stop sign, dog, cow, etc.) | Fast CPU/GPU inference (suitable for live laptop demo without CUDA), reproducible automatic weight download, strong baseline accuracy |
| **Backend Alternative** | `yolo11n.pt` (configurable via `SIGHTLINE_YOLO_MODEL`) | 2.6M (~5.4 MB) | AGPL-3.0 | 80 COCO classes | Optional drop-in upgrade via env var |
| **Browser Edge Fallback** | `@tensorflow-models/coco-ssd` (`lite_mobilenet_v2`) | ~4 MB TF.js weights | Apache-2.0 | 80 COCO classes | Enables genuine in-browser webcam inference on static HTTPS deployments (Vercel) when the Python backend is not running |

> **Important Scope Integrity:** Neither COCO-pretrained YOLO nor COCO-SSD detects potholes, road cracks, black ice, fog density meters, or hidden obstacles around blind curves. SIGHTLINE explicitly lists unsupported conditions under Category D (*Cannot be reliably determined from available camera input*).

---

## 4. Four-Tier Epistemic Classification

Every analytical finding returned by the backend carries an `epistemic_tier`:

- **Tier A — Directly Detected (`detected`):** Output directly from ML object detector weights (bounding box, class, confidence).
- **Tier B — Geometrically Estimated (`geometric`):** Computed by deterministic OpenCV image processing (road corridor polygon, Canny/Hough lane markings, vanishing point, estimated curvature index).
- **Tier C — Heuristic / Model-Estimated Depth & Visibility (`estimated`):** Monocular distance under explicit flat-road pinhole assumptions (camera height `h`, vertical FOV, pitch angle) and contrast/haze/darkness visibility proxy. Always paired with uncertainty bounds and calibration status.
- **Tier D — Undeterminable (`undeterminable`):** Road geometry beyond the visible horizon or occluded by a curve/crest/vehicle, pavement friction coefficient `μ`, tyre condition, brake fade, or uncalibrated surface defects.

---

## 5. Physics-Based Dynamic Speed-Risk Model (SI Units)

All internal calculations run in **SI units** (`m`, `s`, `m/s`, `m/s²`):

- **Perception-Reaction Distance:** `d_reaction = v * t_reaction` (default `t_reaction = 1.5 s` alert/rural assumption; user-configurable with transparent documentation; IRC:73/AASHTO design value is 2.5 s).
- **Braking Distance:** `d_braking = v² / (2 * a_braking)` where `a_braking = μ_eff * g * η_brake`, clearly exposing assumed road surface condition (`dry`, `wet`, `gravel`, `unknown`) and explicit safety margin factor `M`.
- **Total Required Stopping Distance:** `d_total = d_reaction + d_braking`
- **Available Sight Distance:** `d_avail = min(d_visibility_lower_bound, d_corridor_obstacle_distance)` (when available and sufficiently calibrated).
- **Safety Margin:** `margin_m = d_avail - d_total`
- **Curved-Road Lateral Acceleration Limit:** When curve radius `R` is estimated, `v_curve_max = sqrt(a_lat_max * R)` (default conservative `a_lat_max = 2.0 m/s²`, ~0.20 g).
- **Conservative Advisory Speed:** Solved analytically from the quadratic `v * t_r + v² / (2 * a_b) = d_avail / safety_factor`, capped by `v_curve_max` (if curved) and `v_posted_limit` (if entered/known).
- **Honest Missing-Data Handling:** If `speed_m_s` is missing OR `d_avail` is unavailable/unreliable, status returns `INSUFFICIENT_DATA` and `advisory_speed_kmh = null`. Never invented.

### Risk Classification Thresholds

| Level | Condition |
|---|---|
| `INSUFFICIENT_DATA` | Vehicle speed unavailable OR neither calibrated sight distance nor reliable obstacle distance is available |
| `LOW` | `d_total <= 0.65 * d_avail` and no immediate in-corridor VRU hazard within `1.2 * d_total` |
| `MODERATE` | `0.65 * d_avail < d_total <= 0.90 * d_avail` OR visibility degraded / curve detected |
| `HIGH` | `0.90 * d_avail < d_total <= 1.15 * d_avail` OR pedestrian/cyclist/animal inside road corridor within `1.5 * d_total` |
| `CRITICAL` | `d_total > 1.15 * d_avail` OR obstacle inside road corridor within `1.0 * d_total` |

---

## 6. API Surface

- `GET /api/health` — Engine status, loaded model weights, device (CPU/CUDA), DB backend, version.
- `POST /api/analyze` — Multipart JPEG/PNG frame + optional JSON telemetry (speed, calibration, condition).
- `WS /ws/analyze` — Low-latency real-time streaming frame analysis (returns detections, geometry, sight distance, risk, warnings, latency breakdown).
- `POST /api/risk/calculate` — Pure physics endpoint for reproducible speed-risk verification & unit testing.
- `GET /api/hazards` — List persistent hazards with category/verification/bounds filters.
- `POST /api/hazards` — Record a hazard (with duplicate spatial-temporal deduplication within 40 m / 5 min and optional privacy-safe thumbnail).
- `PATCH /api/hazards/{id}/verify` — Human verification workflow (`unverified` → `verified` / `dismissed`).
- `GET /api/hazards/nearby` — Query previously recorded hazards near live GPS coordinates for advance warning.
- `GET /api/infrastructure/recommendations` — Evidence-linked road authority recommendations derived strictly from actual stored hazard records.
- `GET /api/metrics` — Real runtime latency telemetry (rolling window of actual processed frames) + latest evaluation run report if generated by `backend/eval/evaluate.py`.

---

## 7. Security, Privacy & Data Authenticity

- No fake detections, no random risk jitter, no seeded fake accident markers on the map.
- Secrets and DB connection strings live only on the backend (`.env`).
- Hazard snapshot images are optional and stored only when explicitly confirmed by the user; guidance notes face/plate redaction before public authority sharing.
- Clear separation between `LIVE MODE` and `RECORDED VIDEO TEST MODE`.

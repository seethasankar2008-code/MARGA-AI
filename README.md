# MARGA AI
### The road doesn't need another warning. It needs intelligence before the danger.

**From road-scene understanding to proactive road-safety intelligence.**

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Explore%20MARGA%20AI-8A63D2?style=for-the-badge)](https://marga-ai-eight.vercel.app/)
[![GitHub](https://img.shields.io/badge/GitHub-Source%20Code-181717?style=for-the-badge&logo=github)](https://github.com/seethasankar2008-code/MARGA-AI)

---

## 01 — THE QUESTION WE SHOULD BE ASKING

Imagine a vehicle approaching a sharp curve.

The road has a speed limit. The driver is following it. But visibility is limited, the road geometry is changing, and the stopping distance may be greater than expected.

**Is the posted speed limit still safe?**

Most conventional road-safety systems focus on what has already happened or rely on fixed warnings.

But road conditions are never fixed.

MARGA AI explores a different approach: understanding the road environment, evaluating changing risk conditions, and communicating meaningful safety intelligence before a potential danger becomes an incident.

> **A road can be legally driven at a particular speed and still be unsafe at that speed.**

---

## 02 — WHAT IS MARGA AI?

MARGA AI is a camera-first, AI-assisted road-safety intelligence platform designed to move beyond isolated hazard detection.

Built around the SIGHTLINE road-intelligence engine, it combines computer vision, road geometry analysis, visibility estimation, speed-risk assessment and persistent hazard information.

Rather than simply asking:

*What objects are visible on the road?*

MARGA AI explores deeper questions:

- What is happening on this road segment?
- How might the road geometry influence safe speed?
- Is the available visibility sufficient for the current conditions?
- What factors are contributing to the identified risk?
- What information can help road authorities make better infrastructure decisions?

**The goal is not merely to detect danger. It is to make road risk more understandable, measurable and actionable.**

---

## 03 — TWO PERSPECTIVES. ONE SAFER ROAD.

MARGA AI connects two important perspectives of road safety.

### A. DRIVER DASHBOARD — Intelligence on the Move

The driver interface focuses on understanding the immediate driving environment.

**Key capabilities:**

- Live Road-Scene Monitoring — Processes camera input to identify supported road-scene objects.
- Road Intelligence — Examines road-corridor geometry, curvature and visibility indicators.
- Dynamic Speed-Risk Analysis — Uses speed, stopping-distance physics and available road-condition indicators to assess risk.
- Hazard Memory — Displays previously recorded hazard observations associated with geographical locations.
- Driver Alerts — Provides visual and audio warnings based on configured warning conditions.

### B. AUTHORITY DASHBOARD — Intelligence Beyond Individual Vehicles

A road-safety problem is not always isolated to one vehicle.

Sometimes, the same geographical road segment repeatedly presents risks.

The authority interface is designed to help examine road-safety patterns at a broader level.

**Key capabilities:**

- Risk Overview — Summarises available road-risk information.
- Geographic Risk Mapping — Visualises recorded observations across road locations.
- Segment-Level Intelligence — Organises road observations around individual geographical segments.
- Risk Trends — Helps examine changes in recorded risk information.
- Hazard Clusters — Highlights geographical concentrations of recorded observations.
- Action Centre — Presents information that can support infrastructure-related decisions.
- NIGHTGUARD — Dedicated night-time visibility and glare-related safety intelligence.

**The distinction:** The driver needs immediate awareness. Authorities need information that can support long-term road-safety improvements.

---

## 04 — WHAT HAPPENS BEHIND THE SCREEN?

MARGA AI brings multiple engineering components together.

| Intelligence layer | What it contributes |
|---|---|
| Computer Vision | Supported object detection from camera input |
| Road Geometry | Lane/corridor and curvature-related analysis |
| Visibility Analysis | Camera-based sight-distance estimation |
| Speed-Risk Engine | Stopping-distance and curve-related physics |
| Geolocation | Browser GPS-based location and speed information |
| Hazard Memory | Persistent storage of recorded road observations |
| Warning Engine | Condition-based visual and audio alerts |

### The intelligence pipeline

```text
CAMERA / ROAD INPUT
        |
        v
OBJECT DETECTION
        |
        v
ROAD GEOMETRY & VISIBILITY
        |
        v
SPEED-RISK ASSESSMENT
        |
        v
EXPLAINABLE RISK INDICATORS
        |
        +----------------------+
        |                      |
        v                      v
 DRIVER DASHBOARD       AUTHORITY DASHBOARD
        |                      |
        v                      v
 DRIVER ALERTS          ROAD-SAFETY INSIGHTS
```

Each layer contributes a different piece of information. The platform should not treat every estimated value as a directly measured fact.

---

## 05 — THE ENGINEERING THAT MAKES IT DIFFERENT

### 01. Segment-Level Intelligence

Moves beyond viewing road hazards as disconnected events by associating recorded observations with geographical road segments.

### 02. Explainable Risk Assessment

Instead of presenting an unexplained AI-generated risk score, the platform exposes contributing indicators such as speed, visibility and road geometry.

### 03. Physics-Based Speed-Risk Analysis

Uses stopping-distance calculations and curve-related lateral acceleration principles to examine whether driving speed is appropriate for the available inputs.

### 04. Road Hazard Memory

Retains recorded observations so that road-safety information can be examined beyond a single camera session.

### 05. Night-Time Safety Intelligence

NIGHTGUARD explores visibility and glare-related road-safety conditions, extending the system's focus beyond ordinary daytime road scenes.

### 06. Honest AI Outputs

Separates model detections, geometric estimates, calculated values and information that cannot reliably be determined from the available input.

**Because a convincing dashboard is not the same as a trustworthy safety system.**

---

## 06 — TECHNOLOGY STACK

| Layer | Technologies |
|---|---|
| Frontend | React, TypeScript, Vite |
| UI & Visualization | Web-based dashboards, Leaflet, OpenStreetMap |
| Backend | Python, FastAPI |
| Computer Vision | OpenCV |
| Object Detection | YOLOX / Ultralytics YOLO |
| Browser ML | TensorFlow.js, COCO-SSD |
| Numerical Computing | NumPy |
| Data Validation | Pydantic |
| Storage | SQLite |
| Communication | REST API, WebSocket |
| Geolocation | Browser Geolocation API |

### Engineering foundations

- Modular frontend and backend architecture.
- Camera-based inference pathways.
- Physics calculations using SI units.
- Persistent road-observation storage.
- Explicit handling of unavailable or uncalibrated measurements.

---

## 07 — DATA INTEGRITY IS NOT OPTIONAL

Road-safety intelligence must be honest about what it knows.

MARGA AI follows an important engineering principle:

**Never manufacture certainty where the system has insufficient evidence.**

The system distinguishes between:

- **Detected:** Outputs produced by supported machine-learning models.
- **Estimated:** Values derived from camera geometry or available calibration.
- **Calculated:** Values obtained through mathematical and physics-based models.
- **Unavailable:** Information that cannot reliably be established from the available inputs.

Examples:

- Without GPS information, vehicle speed should not be presented as a real GPS measurement.
- Without camera calibration, unsupported physical distance values should not be displayed as measured distances.
- An empty hazard map should remain empty until observations are recorded.
- Model performance metrics should come from actual evaluation runs, not assumed accuracy percentages.

**Trust is a technical requirement, not a design feature.**

---

## 08 — RESEARCH & EVALUATION

The project references established computer-vision and road-scene datasets for evaluation and research.

| Dataset | Research relevance |
|---|---|
| BDD100K | Diverse driving-scene understanding |
| KITTI | Autonomous-driving and perception research |
| TuSimple | Lane-detection research |
| IDD | Diverse Indian road-scene conditions |

These datasets provide research references for evaluating relevant components. Their mention does not imply that all models have been trained on them.

No dataset reference should be interpreted as proof of deployment-level performance.

---

## 09 — GETTING STARTED

Want to explore the engineering behind MARGA AI?

### Prerequisites

- Python 3.10+
- Node.js and npm
- Git

### Clone the repository

```bash
git clone https://github.com/seethasankar2008-code/MARGA-AI.git

cd MARGA-AI
```

### Start the backend

```bash
cd backend

python -m pip install -r requirements.txt

python -m uvicorn app.main:app --host 127.0.0.1 --port 8001 --reload
```

Backend health check:

`http://127.0.0.1:8001/api/health`

API documentation:

`http://127.0.0.1:8001/docs`

### Start the frontend

Open another terminal:

```bash
cd frontend

npm install

npm run dev
```

Open:

`http://localhost:5173`

### Run backend tests

```bash
cd backend

python -m pytest -v
```

### Build and type-check frontend

```bash
cd frontend

npm run typecheck

npm run build
```

---

## 10 — PROJECT STRUCTURE

```text
MARGA-AI/
│
├── backend/
│   ├── app/
│   │   ├── main.py
│   │   ├── detector.py
│   │   ├── geometry.py
│   │   ├── physics.py
│   │   ├── warnings.py
│   │   ├── database.py
│   │   └── schemas.py
│   │
│   ├── eval/
│   ├── tests/
│   └── requirements.txt
│
├── frontend/
│   ├── src/
│   │   ├── components/
│   │   ├── hooks/
│   │   ├── lib/
│   │   └── App.tsx
│   │
│   └── package.json
│
├── docs/
│   └── ARCHITECTURE.md
│
├── netlify.toml
├── render.yaml
└── README.md
```

---

## 11 — SEE THE SYSTEM IN ACTION

**Explore the live application:**

https://marga-ai-eight.vercel.app/

**Explore the source code:**

https://github.com/seethasankar2008-code/MARGA-AI

---

## 12 — BUILT FOR A BIGGER PURPOSE

MARGA AI is developed in the context of the **Road Safety Innovation Challenge 2027 — Theme 1: Safer Speeds on Rural Roads and Highways.**

The project explores how computer vision, road geometry, physics-based calculations and geographical intelligence can contribute to a more informed approach to road safety.

It is an engineering prototype, not a certified Advanced Driver Assistance System (ADAS), autonomous braking system or guarantee of accident prevention. Its estimates depend on available inputs, calibration and environmental conditions.

---

## 13 — THE IDEA THAT DRIVES US

A road-safety system should do more than tell us what went wrong.

It should help us understand what makes a road risky, where that risk is repeatedly observed, and what information could help prevent the next incident.

We are exploring a future where road intelligence is not limited to the vehicle, the camera or the dashboard.

**It becomes part of how we understand and improve the road itself.**

---

<p align="center">

### MARGA AI

**SEE THE ROAD. UNDERSTAND THE RISK. MOVE TOWARDS PREVENTION.**

*Engineering intelligence for safer roads.*

</p>

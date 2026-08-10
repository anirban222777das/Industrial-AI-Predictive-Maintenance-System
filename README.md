# Industrial AI Predictive Maintenance System

An end-to-end AI/ML predictive maintenance platform that combines a synthetic industrial digital twin, calibrated XGBoost inference, real-time WebSocket telemetry, FastAPI services, and a React-based factory control center.

![Dashboard Overview](screenshots/dashboard.png)

## Key Features

- **Predictive maintenance inference**
- **XGBoost gradient-boosted decision trees**
- **Isotonic probability calibration**
- **0.31 classification threshold**
- **Real-time WebSocket telemetry** (2Hz broadcast)
- **REST API**
- **5,000-machine simulation**
- **Virtualized machine grid**
- **SHAP explainability**
- **XGBoost tree-path visualization**
- **Controlled demonstration mode**
- **Ground-truth isolation**
- **Automated testing**
- **Performance benchmarking**

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-005571?style=for-the-badge&logo=fastapi)
![XGBoost](https://img.shields.io/badge/XGBoost-1582e0?style=for-the-badge)
![React](https://img.shields.io/badge/React-20232A?style=for-the-badge&logo=react&logoColor=61DAFB)
![TypeScript](https://img.shields.io/badge/TypeScript-007ACC?style=for-the-badge&logo=typescript&logoColor=white)
![Vite](https://img.shields.io/badge/Vite-646CFF?style=for-the-badge&logo=vite&logoColor=white)
![WebSocket](https://img.shields.io/badge/WebSocket-010101?style=for-the-badge)
![Pytest](https://img.shields.io/badge/Pytest-0A9EDC?style=for-the-badge&logo=pytest&logoColor=white)
![Vitest](https://img.shields.io/badge/Vitest-FCC72B?style=for-the-badge&logo=vitest&logoColor=white)

---

## 🏗 System Architecture

The system utilizes an asynchronous event-driven architecture, clearly separating the high-frequency physics simulator from the ML inference pipeline and the client-facing APIs.

```mermaid
flowchart TD
    A[Simulator] --> B[Inference Runner]
    B --> C[XGBoost Pipeline]
    C --> B
    B --> D[FastAPI Backend]
    D --> E[WebSocket]
    D --> F[REST API]
    E --> G[React Dashboard]
    F --> G
```

For more details, see [Architecture Documentation](docs/architecture.md).

## 🧠 Machine Learning Pipeline

The project uses a highly calibrated **XGBoost ensemble** (100 trees), processed through `StandardScaler` and `OneHotEncoder`, and finalized with **Isotonic Calibration**. The classification boundary is mathematically locked at `0.31`.

![Precision vs Recall](artifacts/plots/thresholds/precision_vs_recall.png)
![Reliability Diagram](artifacts/plots/calibration/reliability_diagram.png)

For more details, see [ML Pipeline Documentation](docs/ml-pipeline.md).

## 🔍 Explainability

Because ML models shouldn't be black boxes in industrial settings, this project provides two distinct methods for explainability:
1. **SHAP (SHapley Additive exPlanations)**: Macro-level analysis of feature contributions across the entire 100-tree ensemble.
![SHAP Feature Importance](artifacts/plots/shap/beeswarm.png)
2. **XGBoost Decision Tree Path Visualization**: Micro-level tracking of telemetry logic through a single tree in real-time.

For more details, see [Explainability Documentation](docs/explainability.md).

---

## 🚀 Installation & Setup

### 1. Clone the repository
```bash
git clone https://github.com/anirban222777das/Industrial-AI-Predictive-Maintenance-System.git
cd Industrial-AI-Predictive-Maintenance-System

```

### 2. Backend Setup (Python)
It is recommended to use a virtual environment.
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

> [!NOTE]
> **Mac Users**: XGBoost requires the OpenMP runtime. If you encounter an `XGBoostError` (Library not loaded: libomp.dylib), run:
> ```bash
> brew install libomp
> ```
> Alternatively, you can run the project in a Conda environment which handles the OpenMP dependency automatically.

Set up environment variables:
```bash
cp .env.example .env
```

### 3. Frontend Setup (Node.js)
```bash
cd frontend
npm install
```

---

## 🏃 Running the Application

The backend and frontend run independently.

### Backend Startup
From the project root:
```bash
python -m uvicorn src.api.app:app --reload
```
*The backend runs at `http://localhost:8000`. We use `uvicorn` as the ASGI server to handle high-concurrency WebSocket connections efficiently.*

### Frontend Startup
In a separate terminal, from the `frontend` directory:
```bash
npm run dev
```
*The React dashboard runs at `http://localhost:5173`. Vite provides rapid hot-module replacement during development.*

---

## 🎮 Controlled Demonstration Mode

![Degradation Simulation](screenshots/degradation_simulation.png)

By default, the simulator physics rely on a slow natural degradation curve. To quickly demonstrate a machine failure to stakeholders, you can enable **Demo Mode**.

1. Edit your `.env` file to include:
   ```ini
   DEMO_MODE=true
   ```
2. Restart the backend.
3. Open a Machine Detail View in the dashboard and click **Start Degradation**. 
4. Watch the synthetic sensor overrides force the XGBoost model to trigger a prediction in under 15 seconds.

*Note: This feature is strictly bounded and automatically expires. See [Security Documentation](docs/security.md) for architecture and isolation details.*

---

## 📚 API Reference

### REST Endpoints
- `GET /api/factory` - Global factory statistics
- `GET /api/machines` - List of all machines (paginated)
- `GET /api/machines/{id}` - Current state of a specific machine
- `GET /api/machines/{id}/history` - Bounded time-series history
- `GET /api/machines/{id}/explanation` - Generates SHAP explanation
- `GET /api/explain/tree/{tree_index}` - Extracts raw XGBoost tree topology
- `GET /api/demo/status` - Returns current demo availability
- `POST /api/demo/start/{machine_id}` - Triggers synthetic degradation
- `POST /api/demo/stop` - Cancels active demo

### WebSocket Endpoint
- `ws://localhost:8000/ws/factory` - Broadcasts compressed factory snapshots at 2Hz. Payload includes only factory metrics and predicted failing machine IDs.

---

## 🧪 Testing

The repository maintains strict test coverage across ML integrity, simulator bounds, and frontend behavior.

**Run Backend Tests:**
```bash
python -m pytest tests/ -v
```
*(17 tests verifying simulator physics, API boundaries, and ground-truth isolation)*

**Run Frontend Tests:**
```bash
cd frontend
npx vitest run
```
*(5 tests verifying React rendering, privacy defense-in-depth, and state management)*

---

## 📊 Performance & Benchmarks

![Performance Stats](screenshots/Stats.png)
![System Stats](screenshots/stats2.png)

The system is optimized for scale. See [Performance Benchmarks](docs/performance.md) for full metrics.
- **REST Latency**: Under 2ms average response time at 5,000 machines.
- **WebSocket Efficiency**: Factory broadcast payload is < 80 KB even during a catastrophic 5,000-machine failure.

---

## 🔒 Security & Ground-Truth Isolation

The system enforces strict data boundaries. True machine health states (`ground_truth_failure`, `health_state`) are isolated inside the simulator and are **never** exposed to the ML inference pipeline or the frontend client. 

See [Security Documentation](docs/security.md) for more details.

---

## ⚠️ Limitations & Future Work

This is a portfolio demonstration system, not a production-hardened enterprise deployment.
- **Synthetic Environment**: Driven by the AI4I 2020 dataset, not physical PLC integrations.
- **Stateless Inference**: Does not employ sequential memory (like LSTM/RNN).
- **Single-Node**: Runs locally in memory; does not currently utilize Postgres, TimescaleDB, Kafka, or Kubernetes.

For a full list of constraints and planned improvements, see [Limitations](docs/limitations.md).

---

## 🎭 Just For Fun...
Building industrial predictive maintenance systems isn't *always* just about XGBoost trees and WebSockets! Here's a little behind-the-scenes look at the development process:

<div align="center">
  <img src="screenshots/techie-stereotypes.gif" width="45%" alt="Techie Stereotypes">
  <img src="screenshots/ring-of.gif" width="45%" alt="Ring Of Fire">
</div>

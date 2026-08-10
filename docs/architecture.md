# System Architecture

The Industrial AI Predictive Maintenance System uses a modern, real-time, event-driven architecture. 
It combines a stateful physics simulator, a locked machine learning inference pipeline, an asynchronous Python backend, and a reactive frontend.

```mermaid
flowchart TD
    subgraph Backend [FastAPI Backend]
        Sim[Digital Twin Simulator]
        Runner[Inference Runner]
        ML[XGBoost Pipeline]
        REST[REST API]
        WS[WebSocket Broadcaster]
    end

    subgraph Frontend [React Control Center]
        UI[Dashboard UI]
        State[Zustand Store]
    end

    Sim -- Raw Telemetry (10Hz) --> Runner
    Runner -- Extract Features --> ML
    ML -- Calibrated Probability --> Runner
    Runner -- Snapshot Updates --> WS
    Runner -- History / Explain --> REST
    
    WS -- Real-time Telemetry (2Hz) --> State
    REST -- Detail / SHAP / Tree --> State
    State --> UI
```

## Core Components

### 1. Digital Twin Simulator (`src/simulator/engine.py`)
A fast, vector-based synthetic industrial simulator. 
- Simulates 5,000 machines simultaneously using pandas/NumPy.
- Implements physical degradation physics (Tool Wear increases, torque variations).
- Runs at 10 ticks per second (10Hz) internally.
- Maintains strict isolation of "Ground Truth" (true failure states) which is never exposed to the ML model or frontend.

### 2. Inference Runner (`src/simulator/runner.py`)
The bridge between the simulator and the ML pipeline.
- Polls the simulator state.
- Formats observable telemetry into the required feature vector.
- Invokes the loaded ML pipeline.
- Aggregates predictions into factory-wide snapshots.
- Manages bounded historical telemetry queues for the frontend (keeping the last 50 ticks per machine).

### 3. ML Pipeline (`src/models/validation_calibration.py`)
The core predictive intelligence of the system.
- Encapsulated as a serialized `scikit-learn` Pipeline (`locked_xgboost_pipeline.joblib`).
- Applies standard scaling and one-hot encoding.
- Executes XGBoost inference.
- Applies Isotonic Calibration to output true probabilities.
- Evaluates against the hard `0.31` mathematical threshold.

### 4. FastAPI & WebSockets (`src/api/`)
Provides the communication layer for the system.
- `app.py`: Entry point for the Uvicorn ASGI server.
- `websocket.py`: Broadcasts a compressed global factory snapshot to all connected clients at 2Hz. Payload includes only factory-level metrics and a list of currently predicted failing machines.
- `endpoints/`: Provides RESTful endpoints for deep-dive requests, such as historical graphs, SHAP values, and XGBoost tree visualization.

### 5. React Dashboard (`frontend/`)
The interactive user interface.
- Built with React, TypeScript, and Vite.
- Styled with Tailwind CSS for an industrial "dark mode" aesthetic.
- Uses `Zustand` for global state management.
- Implements **Virtualization** (via `react-window` or equivalent grid techniques) to efficiently render thousands of machine cards without DOM overload.
- Uses `Recharts` to visualize historical telemetry.

## Data Flow & Concurrency
- The simulator and inference runner operate synchronously in a background thread or `asyncio` task to ensure deterministic, locked-step updates.
- The WebSocket broadcaster runs asynchronously, sampling the runner's latest snapshot without blocking the physics tick.
- The frontend separates high-frequency updates (WebSocket) from heavy data-fetching (REST) to maintain 60 FPS performance.

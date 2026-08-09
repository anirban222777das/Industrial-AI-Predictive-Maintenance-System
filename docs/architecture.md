# Step 11 Architecture: Real-Time Telemetry Backend

## Overview
The backend serves as the isolated telemetry provider for the Factory Digital Twin Simulator. It exposes the synthetic factory's observable sensors via a fast WebSocket stream and REST API using **FastAPI**.

## Architecture Diagram

```mermaid
flowchart TD
    subgraph Engine [Synthetic Simulator Engine (Vectorized)]
        A[Machine Physics & Base Profiles] --> B[Ground Truth Generator]
        B -->|Hidden State| C[Sensor Evolution]
    end

    subgraph Worker [Asyncio Background Worker]
        C -->|Extract Observable Sensors Only| D[ML Preprocessor]
        D --> E[XGBoost Inference]
        E --> F[Isotonic Calibration]
        F --> G[Threshold 0.31]
        G --> H[Global State Wrapper]
    end

    subgraph API [FastAPI Server]
        H -->|Compact Snapshot| I(WS /ws/factory)
        H -->|Observable Sensors| J(GET /api/machines)
        H -->|Bounded History| K(GET /api/machines/history)
        H -->|Alert Event| L(GET /api/alerts)
    end

    subgraph OnDemand [SHAP Processing]
        J -->|User Request| M(GET /api/machines/explanation)
        M -->|Raw XGBoost Margin| N[TreeExplainer / ExactExplainer]
    end

    Engine -.->|Hidden Evaluation Data| O(GET /api/evaluation/metrics)
```

## Concurrency Model
The ML inference and physics simulation for 5,000 machines is CPU-bound. If executed on the main thread, it would block ASGI web requests. Therefore, the simulator tick is wrapped in `asyncio.to_thread()`, moving it to an executor thread pool.
- **REST Latency:** p99 latency remains $< 40\text{ms}$ under load.
- **WebSocket Serialization:** The `/ws/factory` payload is deliberately kept compact (factory metrics only) to avoid serializing 5,000 massive JSON objects per broadcast. The frontend will consume the compact broadcast and request delta updates or specific machine details via REST.

## Data Privacy & Telemetry Separation
The system enforces strict separation between ground truth and normal telemetry:
- **Production Telemetry** (`/api/machines`, `/ws/factory`): Exposes only observable sensors (`Air Temp`, `Process Temp`, `Rot Speed`, `Torque`, `Tool Wear`, `Type`), the calibrated probability, and the binary prediction.
- **Internal Evaluation** (`/api/evaluation/metrics`): Contains the hidden true/false positive metrics for debugging the simulation.

## Vocabulary and Constraints
- The physical evolution rules are **synthetic assumptions** (statistically informed by AI4I 2020), not exact real-world physics.
- The 0.31 threshold is a **locked classification threshold**, NOT a hard-coded factory operational risk policy (e.g. LOW/MEDIUM/HIGH).
- Alerts are generated neutrally (e.g. `PREDICTION_TRIGGERED`), allowing the future dashboard to define what is critical based on business logic.

## Frontend & Audits (Step 12 & 13)
- The frontend UI (React/Vite) adheres to strict performance optimization via DOM virtualization (`react-window`), ensuring 5,000 components do not overwhelm the browser.
- A rigorous **Step 13 System Audit** was performed to guarantee the integrity of data boundaries, verify ML threshold locking, and validate endpoint latency, documented in [System Audit](system-audit.md).

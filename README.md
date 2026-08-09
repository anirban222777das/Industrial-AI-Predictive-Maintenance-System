# IndustrialTwin - ML Predictive Maintenance Pipeline

## 1. Problem
We are building the ML Training Pipeline for a predictive maintenance system designed to monitor virtual machines in real time. The goal is to accurately predict machine failures before they occur based on sensor data.

## 2. Dataset
We are using the **UCI AI4I 2020 Predictive Maintenance Dataset**, containing 10,000 data points simulating real factory machines.

## 3. Features
The predictive features used by the model include:
- `Type` (L, M, H - Machine Quality)
- `Air temperature [K]`
- `Process temperature [K]`
- `Rotational speed [rpm]`
- `Torque [Nm]`
- `Tool wear [min]`

*Note: Identifiers (`UDI`, `Product ID`) and failure mode indicators (`TWF`, `HDF`, `PWF`, `OSF`, `RNF`) were explicitly dropped to prevent Data Leakage.*

## 4. Target
The target variable is `Machine failure` (0 = Normal, 1 = Failed).

## 5. Data Preprocessing
- **Transformations:** A scikit-learn `ColumnTransformer` (StandardScaler + OneHotEncoder).

## 6. Validation & Probability Calibration (Step 8)
Using the test set to find the best threshold is a form of data leakage. To properly lock our threshold and calibrate the model's probabilities, we split the original training set into a **new Training set (64%)** and a **Validation set (16%)**. The final **Test set (20%)** remained strictly untouched.

### Calibration
- **Isotonic Calibration** achieved the lowest Brier score (0.01387) and was selected for the final locked pipeline.

### Threshold Selection
- On the validation set, using the calibrated probabilities, we identified the F1-optimal threshold to be **0.31**.

### Final Locked Evaluation (Untouched Test Set)
After locking the preprocessing, XGBoost model, Isotonic calibrator, and 0.31 threshold, we evaluated the system exactly **ONCE** on the final 20% test set:

| System | Threshold | Precision | Recall | F1 | PR-AUC | ROC-AUC | Brier |
|--------|-----------|-----------|--------|----|--------|---------|-------|
| **Properly Locked System** | **0.31** | **79.1%** | **77.9%** | **78.5%** | **0.820** | **0.975** | **0.0125** |

**Final Confusion Matrix:**
- True Negatives: 1918
- False Positives: 14
- False Negatives: 15
- True Positives: 53

## 7. Model Explainability with SHAP (Step 9)
We integrated the **SHAP (SHapley Additive exPlanations)** library to provide both global insights and local per-machine explanations. 

**Important Limitation:** SHAP is applied to the underlying XGBoost model's margin outputs (log-odds), *not* directly to the isotonic-calibrated probabilities. SHAP reveals why the model mathematically shifted its decision, but these SHAP values do not equal strict "percentage points of probability".

### Global Insights
- **Feature Importance:** SHAP confirmed that `Torque` and `Rotational speed` are the most globally dominant features.
- **Nonlinear Relationships:** Dependence plots reveal that the risk associated with `Torque` isn't purely linear. There are specific bands of extreme torque interacting with high rotational speeds that trigger massive risk spikes.

### Post-Hoc Analysis (False Positives vs False Negatives)
By looking at the actual hidden failure modes (`TWF`, `HDF`, `PWF`, `OSF`) after the predictions were made:
- **False Negatives (Missed Failures):** Out of 14 False Negatives in our validation set, **9 were Tool Wear Failures (TWF)**. The SHAP analysis shows that the model correctly identified `Tool wear` as the highest risk factor for these machines, but because the other sensors (Torque, Temp) looked completely normal, the model was mathematically suppressed from crossing the 0.31 threshold. TWF is an isolated failure mode that is exceptionally hard to predict definitively.
- **False Positives (False Alarms):** False positives were overwhelmingly triggered by temporary spikes in `Torque` combined with high `Rotational speed`. The model's logic heavily associates these interactions with Overstrain Failures (OSF) and Power Failures (PWF). The machines mathematically *looked* like they were dying, even if they survived.

## 8. Factory Digital Twin Simulator (Step 10)
To monitor the predictive maintenance model in a dynamic environment, we constructed the **Factory Digital Twin Simulator**. 

> **CRITICAL ASSUMPTION LIMITATION:** This is a synthetic factory simulation derived from the statistical characteristics of the AI4I 2020 benchmark dataset. It is not a physical simulation of a real industrial plant. The physical evolution rules and failure thresholds are purely synthetic assumptions built to mimic the dataset's footprint.

### Architecture
- **Vectorized Engine:** The simulator is built using Pandas/NumPy vectorization, capable of tracking the distinct identities and states of $5,000$ concurrent machines without individual Python update loops.
- **Strict Separation of Ground Truth vs Prediction:** The simulation engine manages hidden ground truth health states (`HEALTHY`, `DEGRADING`, `ANOMALOUS`, `FAILED`, `MAINTENANCE`). The ML model operates totally blind to this, observing only the resulting synthetic sensors. 
- **Physics Emulation:** The simulator correctly bounds parameters, ensuring Air Temp and Process Temp stay heavily correlated ($r \approx 0.98$), while Torque stays rigorously inversely correlated to Rotational Speed ($r \approx -0.92$).
- **On-Demand SHAP:** Because generating local SHAP values for thousands of machines continuously is too expensive, SHAP is generated exclusively on-demand during alert states.

### Benchmark Results
The system easily scales:
- **N = 100 Machines:** 16,826 machines processed / sec (168 ticks/sec)
- **N = 1,000 Machines:** 53,410 machines processed / sec (53 ticks/sec)
- **N = 5,000 Machines:** 66,174 machines processed / sec (13 ticks/sec)
Average ML Inference latency for 5,000 concurrent machines via XGBoost is $< 6\text{ms}$.

## 9. Real-Time Telemetry Backend (Step 11)
We implemented a high-performance **FastAPI & WebSockets** backend serving as the intermediate layer between the simulator and the future control center dashboard. For a detailed architectural breakdown, see [Architecture Documentation](docs/architecture.md).

### Concurrency & Performance
To prevent the synchronous 5,000-machine simulation loop from blocking HTTP requests, the simulator is offloaded using `asyncio.to_thread()`. 
- **REST Latency:** p99 latency for API requests remains **< 40ms** even while the 5,000-machine physics engine runs in the background.

### API Endpoints
To start the backend server locally from the repository root:
```bash
python -m uvicorn src.api.app:app --reload
```

- `GET /api/factory/snapshot`: Compact factory metrics.
- `WS /ws/factory`: Compact WebSocket broadcasts at 500ms intervals.
- `GET /api/machines/{machine_id}`: Observable real-time sensors for one machine.
- `GET /api/machines/{machine_id}/history`: Bounded tick history.
- `GET /api/machines/{machine_id}/explanation`: On-demand SHAP explanation generation.
- `GET /api/alerts`: Bounded queue of neutral alert events (e.g., `PREDICTION_TRIGGERED`).
- `GET /api/evaluation/metrics`: Internal debugging endpoint accessing hidden synthetic ground truth metrics.

> **DATA PRIVACY ENFORCEMENT:** Normal telemetry endpoints strictly expose observable sensors. Hidden variables like `ground_truth_failure` or internal `health_state` are securely isolated and never leaked into the production-style data stream.

## 10. Factory Control Center (Step 12)
The frontend Factory Control Center was implemented as a Single Page Application using **React**, **Vite**, **TypeScript**, and **Tailwind CSS**. It follows an industrial dark mode aesthetic and provides a 3-pane layout for observing live telemetry.

### Architecture
- **Massive Scale Virtualization:** Utilizing `react-window`, the Machine Explorer pane renders 5,000 distinct machine cells simultaneously without DOM lag.
- **WebSocket Reactivity:** The application subscribes to the `/ws/factory` endpoint. The `Zustand` store drives reactive updates across the UI, triggering real-time visual alerts (e.g. blinking cells) when machines fail the prediction threshold.
- **On-Demand Diagnostics:** Selecting a machine queries its historical tick buffer and visualizes `Torque`, `Rotational Speed`, and Calibrated Probabilities over time using **Recharts**.

## 11. Complete System Audit & Hardening (Step 13)
To guarantee data boundaries and system integrity, a rigorous **End-to-End System Audit** was completed. 
Read the full details in the [System Audit Report](docs/system-audit.md).

### Key Audit Findings
1. **Perfect Ground Truth Isolation:** The system's hidden synthetic variables (`ground_truth_failure`, `health_state`, `TWF`, etc.) were provably contained to the internal simulator via extensive Python tests (`tests/test_api.py`) and Frontend Defense-In-Depth tests (`Dashboard.test.tsx`).
2. **ML Pipeline Integrity Locked:** We verified that high-frequency prediction utilizes the exact XGBoost pipeline saved in Step 8. The probability classification threshold `0.31` remains strictly a mathematical boundary and is accurately termed `PREDICTION TRIGGERED` on the frontend, avoiding incorrect risk policies like `CRITICAL RISK`.
3. **High Performance Scalability:** At 5,000 active machines, the serialized WebSocket payload remains bounded at `~78 KB`. REST API responsiveness stays remarkably stable with `p99 latency < 30ms`, proving the `asyncio.to_thread` architecture successfully isolates CPU-bound vector math from I/O bounds.

All components passed audit.

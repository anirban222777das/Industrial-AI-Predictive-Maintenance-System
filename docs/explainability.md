# Explainability (SHAP & Decision Trees)

The system provides two distinct ways to interpret the XGBoost model's predictions, aiming to provide both macro-level and micro-level transparency.

## 1. SHAP (SHapley Additive exPlanations)

SHAP provides the **macro-level** explanation. It calculates the marginal contribution of each feature across the *entire* 100-tree ensemble.

- **Purpose**: To understand which sensors are driving the overall model consensus for a specific machine at a specific point in time.
- **Output**: A sorted list of features that increase or decrease the risk of failure.
- **Limitation**: Due to computational overhead, SHAP values are computed on-demand via the REST API (`GET /api/machines/{id}/explanation`), not broadcast in the high-frequency WebSocket payload.
- **Note**: The SHAP explainer (`TreeExplainer`) operates on the raw margin of the XGBoost model, prior to isotonic calibration.

## 2. XGBoost Decision Tree Path Visualization

The Tree Path Visualization provides the **micro-level** explanation. It traces the exact deterministic decision path through one specific tree in the ensemble.

- **Purpose**: To demystify the "black box" by showing a human-readable flow of logic (if/else).
- **Backend Architecture**: The system uses `get_booster().get_dump(dump_format='json')` to extract the structural topology of the tree without altering the model.
- **Frontend Architecture**: A recursive React component evaluates the machine's current telemetry against the node thresholds and highlights the active path.
- **Preprocessing Transparency**: The internal tree thresholds operate on *scaled* data. The backend transmits the `StandardScaler` parameters alongside the tree, and the frontend mathematically reverses the transformation to display thresholds in raw units (e.g., `Tool Wear < 180.0 min`).
- **Limitation**: The visualization shows only 1 of the 100 trees. The single tree does not represent the full model, nor does its leaf value directly equal the final calibrated probability.

```mermaid
flowchart LR
    A[Machine Telemetry]
    B[Preprocessing]
    C[XGBoost Ensemble]
    D[Tree 1]
    E[Tree 2]
    F[...]
    G[Tree 100]
    H[Calibrated Probability]

    A --> B
    B --> C
    C --> D
    C --> E
    C --> F
    C --> G
    D --> H
    E --> H
    F --> H
    G --> H
```

Both tools are available side-by-side in the Machine Detail View to provide comprehensive model transparency.

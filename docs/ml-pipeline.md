# Machine Learning Pipeline

The predictive maintenance intelligence is driven by a highly calibrated XGBoost classification model.

## Model Architecture

**XGBoost is a gradient-boosted decision-tree ensemble, not a neural network.**

It builds a series of 100 sequential binary decision trees where each tree attempts to correct the errors of the preceding ones. At inference time, the model evaluates a machine's telemetry across all 100 trees and aggregates the leaf scores to produce a final margin, which is then mapped to a probability.

## The Inference Pipeline

The complete end-to-end inference path is encapsulated in a single `scikit-learn` `Pipeline` artifact (`locked_xgboost_pipeline.joblib`).

```mermaid
flowchart TD
    A[Raw Telemetry] --> B[ColumnTransformer]
    
    subgraph Preprocessing
        B -->|Numeric| C[StandardScaler]
        B -->|Categorical| D[OneHotEncoder]
    end
    
    C --> E[XGBoost Classifier]
    D --> E
    
    E -->|Raw Margin| F[Isotonic Calibration]
    F -->|Calibrated Probability| G{Threshold: 0.31}
    
    G -->|> 0.31| H[PREDICTION_TRIGGERED = 1]
    G -->|< 0.31| I[PREDICTION_CLEARED = 0]
```

### 1. Preprocessing
Before hitting the XGBoost trees, features are transformed:
- **Numerical Features** (`Air temperature [K]`, `Process temperature [K]`, `Rotational speed [rpm]`, `Torque [Nm]`, `Tool wear [min]`): Transformed using `StandardScaler` to have a mean of 0 and a variance of 1.
- **Categorical Features** (`Type` - L, M, H): Transformed using `OneHotEncoder` into binary dummy variables.

### 2. Isotonic Calibration
XGBoost outputs pseudo-probabilities that often require calibration for real-world reliability. This project utilizes an `IsotonicRegression` calibrator trained on a hold-out validation set. 
- **Result**: A model prediction of `P = 0.40` means there is genuinely a 40% chance of failure within the bounds of the training distribution.

### 3. Classification Threshold
The project strictly enforces a classification threshold of `0.31`.
- **Why 0.31?**: This threshold was mathematically selected via a Precision-Recall sweep on the validation set to maximize the F1-score (balancing false positives and false negatives). 
- It is a rigid mathematical boundary, not a generic "Low/Medium/High Risk" band. If `P >= 0.31`, the model formally predicts a failure (Class 1).

## Model Integrity
The ML pipeline is "locked". At startup, the system loads `locked_xgboost_pipeline.joblib` and `locked_config.json`. The simulator and API do not retrain or mutate this model during runtime, ensuring complete scientific reproducibility.

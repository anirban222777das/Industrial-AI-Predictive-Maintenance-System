from pydantic import BaseModel, Field
from typing import List, Optional

# 1. Telemetry Schemas (Strictly no ground truth)
class MachineTelemetry(BaseModel):
    machine_id: str
    timestamp_tick: int
    machine_type: str
    air_temperature: float = Field(..., alias="Air temperature [K]")
    process_temperature: float = Field(..., alias="Process temperature [K]")
    rotational_speed: float = Field(..., alias="Rotational speed [rpm]")
    torque: float = Field(..., alias="Torque [Nm]")
    tool_wear: float = Field(..., alias="Tool wear [min]")
    failure_probability: float
    prediction: int

    class Config:
        populate_by_name = True

class MachineSummary(BaseModel):
    machine_id: str
    machine_type: str

class MachineListResponse(BaseModel):
    total_machines: int
    machines: List[MachineSummary]

class FactorySnapshot(BaseModel):
    timestamp_tick: int
    total_machines: int
    predicted_failures: int
    avg_failure_probability: float
    max_failure_probability: float

# 2. Alert Schemas (Neutral Vocabulary)
class AlertEvent(BaseModel):
    alert_id: str
    machine_id: str
    timestamp_tick: int
    event_type: str  # e.g., PREDICTION_TRIGGERED, PREDICTION_CLEARED
    failure_probability: float
    prediction: int
    previous_probability: Optional[float] = None
    sensor_snapshot: dict

class AlertHistoryResponse(BaseModel):
    total_alerts: int
    limit: int
    alerts: List[AlertEvent]

# 3. Machine History Response
class MachineHistoryResponse(BaseModel):
    machine_id: str
    history_length: int
    history: List[MachineTelemetry]

# 4. SHAP Explanation Schema
class RiskFactor(BaseModel):
    feature: str
    impact: float
    direction: str

class ExplanationResponse(BaseModel):
    machine_id: str
    timestamp_tick: int
    top_risk_factors: List[RiskFactor]
    protective_factors: List[RiskFactor]
    note: str

# 5. Internal Evaluation Schema (Ground Truth Allowed Here ONLY)
class EvaluationMetrics(BaseModel):
    timestamp_tick: int
    total_observations: int
    true_positives: int
    false_positives: int
    true_negatives: int
    false_negatives: int
    precision: Optional[float]
    recall: Optional[float]
    f1_score: Optional[float]
    simulation_failure_rate: float
    note: str = "SYNTHETIC GROUND TRUTH EVALUATION ONLY"

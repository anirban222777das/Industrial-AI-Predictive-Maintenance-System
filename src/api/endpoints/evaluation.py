from fastapi import APIRouter
from src.api.schemas import EvaluationMetrics
from src.api.state import factory_state

router = APIRouter()

@router.get("/metrics", response_model=EvaluationMetrics)
async def get_evaluation_metrics():
    metrics = factory_state._last_metrics
    if not metrics:
        return EvaluationMetrics(
            timestamp_tick=0,
            total_observations=0,
            true_positives=0,
            false_positives=0,
            true_negatives=0,
            false_negatives=0,
            precision=None,
            recall=None,
            f1_score=None,
            simulation_failure_rate=0.0
        )
        
    tp = metrics["tp"]
    fp = metrics["fp"]
    tn = metrics["tn"]
    fn = metrics["fn"]
    
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
    
    failure_rate = (metrics["actual_failures"] / metrics["total_machines"]) if metrics["total_machines"] > 0 else 0.0
    
    return EvaluationMetrics(
        timestamp_tick=metrics["tick"],
        total_observations=tp + fp + tn + fn,
        true_positives=tp,
        false_positives=fp,
        true_negatives=tn,
        false_negatives=fn,
        precision=precision,
        recall=recall,
        f1_score=f1,
        simulation_failure_rate=failure_rate
    )

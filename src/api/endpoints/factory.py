from fastapi import APIRouter
from src.api.schemas import FactorySnapshot
from src.api.state import factory_state

router = APIRouter()

@router.get("/snapshot", response_model=FactorySnapshot)
async def get_factory_snapshot():
    # Only return aggregated data, no ground truth
    metrics = factory_state._last_metrics
    if not metrics:
        return FactorySnapshot(
            timestamp_tick=0,
            total_machines=factory_state.runner.sim.num_machines,
            predicted_failures=0,
            avg_failure_probability=0.0,
            max_failure_probability=0.0
        )
        
    state_df = factory_state.runner.sim.state
    avg_prob = float(state_df["ml_probability"].mean()) if not state_df.empty else 0.0
    max_prob = float(state_df["ml_probability"].max()) if not state_df.empty else 0.0
    
    return FactorySnapshot(
        timestamp_tick=metrics["tick"],
        total_machines=metrics["total_machines"],
        predicted_failures=metrics["predicted_failures"],
        avg_failure_probability=avg_prob,
        max_failure_probability=max_prob
    )

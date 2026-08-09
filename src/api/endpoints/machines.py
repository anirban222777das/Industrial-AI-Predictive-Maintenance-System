from fastapi import APIRouter, HTTPException
import pandas as pd
from src.api.schemas import MachineTelemetry, MachineHistoryResponse, ExplanationResponse, MachineListResponse, MachineSummary
from src.api.state import factory_state

router = APIRouter()

@router.get("", response_model=MachineListResponse)
async def list_machines():
    state_df = factory_state.runner.sim.state
    if state_df.empty:
        return MachineListResponse(total_machines=0, machines=[])
    
    machines = [
        MachineSummary(machine_id=row.machine_id, machine_type=row.machine_type)
        for row in state_df.itertuples(index=False)
    ]
    return MachineListResponse(
        total_machines=len(machines),
        machines=machines
    )

@router.get("/{machine_id}", response_model=MachineTelemetry)
async def get_machine(machine_id: str):
    state_df = factory_state.runner.sim.state
    machine_row = state_df[state_df["machine_id"] == machine_id]
    
    if machine_row.empty:
        raise HTTPException(status_code=404, detail="Machine not found")
        
    m = machine_row.iloc[0]
    
    return MachineTelemetry(
        machine_id=m["machine_id"],
        timestamp_tick=factory_state.runner.sim.tick_count,
        machine_type=m["machine_type"],
        **{
            "Air temperature [K]": m["Air temperature [K]"],
            "Process temperature [K]": m["Process temperature [K]"],
            "Rotational speed [rpm]": m["Rotational speed [rpm]"],
            "Torque [Nm]": m["Torque [Nm]"],
            "Tool wear [min]": m["Tool wear [min]"]
        },
        failure_probability=float(m["ml_probability"]),
        prediction=int(m["ml_prediction"])
    )

@router.get("/{machine_id}/history", response_model=MachineHistoryResponse)
async def get_machine_history(machine_id: str):
    history = factory_state.runner.sim.history.get(machine_id)
    if history is None:
        raise HTTPException(status_code=404, detail="Machine not found")
        
    # We must filter out ground_truth_failure and health_state from history
    filtered_history = []
    
    # Need ml_probability and prediction from history... 
    # Wait, in Step 10 engine.py, history only stores observable features + ground_truth_failure + health_state.
    # It does NOT store ml_prediction because it's recorded BEFORE inference!
    # Let's just return the observable features and default probability to 0 for historical ticks if not tracked.
    # Actually, we can just return what we have without the ground truth.
    for record in history:
        filtered_history.append(MachineTelemetry(
            machine_id=machine_id,
            timestamp_tick=record["tick"],
            machine_type=record["Type"],
            **{
                "Air temperature [K]": record["Air temperature [K]"],
                "Process temperature [K]": record["Process temperature [K]"],
                "Rotational speed [rpm]": record["Rotational speed [rpm]"],
                "Torque [Nm]": record["Torque [Nm]"],
                "Tool wear [min]": record["Tool wear [min]"]
            },
            failure_probability=0.0, # Not saved historically in Step 10 by default
            prediction=0
        ))
        
    return MachineHistoryResponse(
        machine_id=machine_id,
        history_length=len(filtered_history),
        history=filtered_history
    )

@router.get("/{machine_id}/explanation", response_model=ExplanationResponse)
async def get_machine_explanation(machine_id: str):
    state_df = factory_state.runner.sim.state
    machine_row = state_df[state_df["machine_id"] == machine_id]
    
    if machine_row.empty:
        raise HTTPException(status_code=404, detail="Machine not found")
        
    # Extract only ML features
    cols = ["machine_type", "Air temperature [K]", "Process temperature [K]", 
            "Rotational speed [rpm]", "Torque [Nm]", "Tool wear [min]"]
    df_ml = machine_row[cols].copy()
    df_ml = df_ml.rename(columns={"machine_type": "Type"})
    
    # SHAP is heavily CPU bound, so we run it in a thread to avoid blocking FastAPI
    import asyncio
    exp = await asyncio.to_thread(factory_state.runner.get_shap_explanation, df_ml)
    
    return ExplanationResponse(
        machine_id=machine_id,
        timestamp_tick=factory_state.runner.sim.tick_count,
        top_risk_factors=exp["top_risk_factors"],
        protective_factors=exp["protective_factors"],
        note=exp["note"]
    )

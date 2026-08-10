import os
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from src.api.state import factory_state

router = APIRouter()

MAX_DEMO_DURATION_SECONDS = 120  # Hard cap: 2 minutes

class DemoStartRequest(BaseModel):
    duration_seconds: int = 30

@router.get("/status")
async def demo_status():
    """Returns current demo state. Available even when DEMO_MODE=false."""
    demo_enabled = os.getenv("DEMO_MODE", "false").lower() == "true"
    runner = factory_state.runner
    is_active = runner.demo_machine_id is not None
    return {
        "demo_enabled": demo_enabled,
        "demo_active": is_active,
        "demo_machine_id": runner.demo_machine_id if is_active else None,
        "ticks_remaining": max(0, runner.demo_end_tick - runner.sim.tick_count) if is_active else 0
    }

@router.post("/start/{machine_id}")
async def start_demo(machine_id: str, req: DemoStartRequest):
    if os.getenv("DEMO_MODE", "false").lower() != "true":
        raise HTTPException(status_code=400, detail="DEMO_MODE is disabled")
    
    if machine_id not in factory_state.runner.sim.state["machine_id"].values:
        raise HTTPException(status_code=404, detail="Machine not found")

    # Enforce hard maximum duration
    clamped_seconds = min(req.duration_seconds, MAX_DEMO_DURATION_SECONDS)
    duration_ticks = clamped_seconds * 10  # SIMULATION_INTERVAL=0.1s → 10 ticks/sec
    factory_state.runner.start_demo(machine_id, duration_ticks)
    
    return {"status": "success", "demo_machine": machine_id, "duration_ticks": duration_ticks}

@router.post("/stop")
async def stop_demo():
    if os.getenv("DEMO_MODE", "false").lower() != "true":
        raise HTTPException(status_code=400, detail="DEMO_MODE is disabled")
        
    factory_state.runner.stop_demo()
    return {"status": "success"}

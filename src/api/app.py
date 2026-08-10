from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager
import asyncio
import json

from src.api.endpoints import factory, machines, alerts, evaluation, demo, explain
from src.api.websocket import ws_manager
from src.api.state import factory_state

import os

# Configurable intervals
SIMULATION_INTERVAL = 0.1
BROADCAST_INTERVAL = 0.5

# CORS Configuration
allowed_origins_env = os.getenv("ALLOWED_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173")
ALLOWED_ORIGINS = [origin.strip() for origin in allowed_origins_env.split(",") if origin.strip()]

# Global background tasks
background_tasks = set()

async def simulation_loop():
    """Continuously runs the FactoryRunner tick using asyncio.to_thread to avoid blocking the event loop."""
    while True:
        await factory_state.run_tick()
        await asyncio.sleep(SIMULATION_INTERVAL)

async def broadcast_loop():
    """Pulls lightweight factory metrics and broadcasts via WebSocket."""
    while True:
        if ws_manager.active_connections:
            metrics = factory_state._last_metrics
            if metrics:
                # Get the IDs of currently predicted failing machines
                state_df = factory_state.runner.sim.state
                if not state_df.empty:
                    failing_machines = state_df[state_df["ml_prediction"] == 1]["machine_id"].tolist()
                else:
                    failing_machines = []
                
                # We broadcast a compact overview, not the full 5000 machine array
                # A future frontend can use this to poll /machines/{id} selectively
                payload = {
                    "timestamp_tick": metrics["tick"],
                    "total_machines": metrics["total_machines"],
                    "predicted_failures": metrics["predicted_failures"],
                    "alerts_in_queue": len(factory_state.alerts),
                    "predicted_failing_machines": failing_machines
                }
                await ws_manager.broadcast(payload)
        await asyncio.sleep(BROADCAST_INTERVAL)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup: spawn tasks
    sim_task = asyncio.create_task(simulation_loop())
    bcast_task = asyncio.create_task(broadcast_loop())
    background_tasks.add(sim_task)
    background_tasks.add(bcast_task)
    
    yield
    
    # Shutdown: cancel tasks
    for task in background_tasks:
        task.cancel()

app = FastAPI(lifespan=lifespan, title="Factory Digital Twin API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include routers
app.include_router(factory.router, prefix="/api/factory", tags=["Factory"])
app.include_router(machines.router, prefix="/api/machines", tags=["Machines"])
app.include_router(alerts.router, prefix="/api/alerts", tags=["Alerts"])
app.include_router(evaluation.router, prefix="/api/evaluation", tags=["Evaluation"])
app.include_router(demo.router, prefix="/api/demo", tags=["Demo"])
app.include_router(explain.router, prefix="/api/explain", tags=["Explain"])

@app.websocket("/ws/factory")
async def websocket_endpoint(websocket: WebSocket):
    await ws_manager.connect(websocket)
    try:
        while True:
            # We don't expect messages from the client yet, just keep connection open
            data = await websocket.receive_text()
    except WebSocketDisconnect:
        ws_manager.disconnect(websocket)

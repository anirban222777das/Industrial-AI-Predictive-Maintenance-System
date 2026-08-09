from fastapi import APIRouter
from src.api.schemas import AlertHistoryResponse
from src.api.state import factory_state

router = APIRouter()

@router.get("", response_model=AlertHistoryResponse)
async def get_alerts(limit: int = 100, machine_id: str = None):
    # Retrieve alerts from the bounded deque
    alerts = list(factory_state.alerts)
    
    if machine_id:
        alerts = [a for a in alerts if a.machine_id == machine_id]
        
    # Apply limit
    alerts = alerts[:limit]
    
    return AlertHistoryResponse(
        total_alerts=len(alerts),
        limit=limit,
        alerts=alerts
    )

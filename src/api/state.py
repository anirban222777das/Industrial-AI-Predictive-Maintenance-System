import asyncio
from collections import deque
import uuid
import pandas as pd
from typing import Dict, Any, List
from src.simulator.runner import FactoryRunner
from src.api.schemas import AlertEvent

class GlobalState:
    """
    Thread-safe wrapper around the FactoryRunner and Bounded Alert Store.
    """
    def __init__(self, num_machines=5000, max_alerts=10000):
        self.runner = FactoryRunner(num_machines=num_machines, seed=42)
        self.max_alerts = max_alerts
        self.alerts = deque(maxlen=max_alerts)
        self.lock = asyncio.Lock()
        
        # Internal cache for faster API reads
        self._last_metrics = {}
        self._last_predictions = {}
        
    async def run_tick(self):
        """Executes a single simulation tick and generates alerts."""
        # The runner.run_tick() handles both physics and ML prediction
        # We run it synchronously inside an executor via asyncio.to_thread in the app
        metrics = await asyncio.to_thread(self.runner.run_tick)
        
        async with self.lock:
            self._last_metrics = metrics
            self._process_alerts()
            
    def _process_alerts(self):
        """Compare current predictions to previous to generate alerts."""
        current_state = self.runner.sim.state
        
        if not self._last_predictions:
            # First tick, just populate
            self._last_predictions = current_state.set_index("machine_id")[["ml_prediction", "ml_probability"]].to_dict('index')
            return
            
        current_preds = current_state.set_index("machine_id")[["ml_prediction", "ml_probability"]].to_dict('index')
        
        for m_id, cur_data in current_preds.items():
            prev_data = self._last_predictions.get(m_id)
            if not prev_data:
                continue
                
            cur_pred = cur_data["ml_prediction"]
            prev_pred = prev_data["ml_prediction"]
            
            event_type = None
            if cur_pred == 1 and prev_pred == 0:
                event_type = "PREDICTION_TRIGGERED"
            elif cur_pred == 0 and prev_pred == 1:
                event_type = "PREDICTION_CLEARED"
                
            if event_type:
                # Get observable sensor snapshot
                m_row = current_state[current_state["machine_id"] == m_id].iloc[0]
                snapshot = {
                    "Type": m_row["machine_type"],
                    "Air temperature [K]": m_row["Air temperature [K]"],
                    "Process temperature [K]": m_row["Process temperature [K]"],
                    "Rotational speed [rpm]": m_row["Rotational speed [rpm]"],
                    "Torque [Nm]": m_row["Torque [Nm]"],
                    "Tool wear [min]": m_row["Tool wear [min]"]
                }
                
                alert = AlertEvent(
                    alert_id=str(uuid.uuid4()),
                    machine_id=m_id,
                    timestamp_tick=self.runner.sim.tick_count,
                    event_type=event_type,
                    failure_probability=float(cur_data["ml_probability"]),
                    prediction=int(cur_pred),
                    previous_probability=float(prev_data["ml_probability"]),
                    sensor_snapshot=snapshot
                )
                self.alerts.appendleft(alert)
                
        self._last_predictions = current_preds

# Singleton instance
factory_state = GlobalState(num_machines=5000)

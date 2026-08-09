import numpy as np
import pandas as pd
from typing import Dict, Any, List
from .config import *

class FactorySimulator:
    """
    Vectorized Factory Digital Twin Simulator.
    Maintains N machines in a Pandas DataFrame for efficient updates.
    Ground Truth health state is fully isolated from the ML observation pipeline.
    """
    def __init__(self, num_machines: int = 1000, random_seed: int = 42, history_size: int = 5):
        self.num_machines = num_machines
        self.rng = np.random.default_rng(seed=random_seed)
        self.tick_count = 0
        self.history_size = history_size
        
        # Initialize Vectorized State
        self._init_machines()
        
        # Bounded History (Circular buffer per machine, or just keep last N ticks in memory)
        self.history = {f"MACHINE_{i:04d}": [] for i in range(self.num_machines)}
        
    def _init_machines(self):
        machine_ids = [f"MACHINE_{i:04d}" for i in range(self.num_machines)]
        
        # Type
        m_types = self.rng.choice(MACHINE_TYPES, p=TYPE_PROBABILITIES, size=self.num_machines)
        
        # Baselines (Each machine has a specific baseline operating profile)
        air_temp_base = self.rng.normal(DIST_MEANS["Air temperature [K]"], DIST_STDS["Air temperature [K]"]/2, self.num_machines)
        rot_speed_base = self.rng.normal(DIST_MEANS["Rotational speed [rpm]"], DIST_STDS["Rotational speed [rpm]"]/2, self.num_machines)
        # Prevent absurd values
        air_temp_base = np.clip(air_temp_base, 295.0, 305.0)
        rot_speed_base = np.clip(rot_speed_base, 1200.0, 2800.0)
        
        self.state = pd.DataFrame({
            "machine_id": machine_ids,
            "machine_type": m_types,
            "health_state": 0, # 0: HEALTHY
            "uptime": 0,
            "air_temp_base": air_temp_base,
            "rot_speed_base": rot_speed_base,
            
            # Current Sensor Values
            "Air temperature [K]": air_temp_base,
            "Process temperature [K]": air_temp_base + TEMP_OFFSET,
            "Rotational speed [rpm]": rot_speed_base,
            "Torque [Nm]": TORQUE_SPEED_CONST / rot_speed_base,
            "Tool wear [min]": self.rng.uniform(0, 200, self.num_machines),
            
            # Ground truth flags
            "ground_truth_failure": False,
            "failure_count": 0
        })
        
    def tick(self):
        """Advances the simulation by 1 step vector-wise."""
        self.tick_count += 1
        
        # 1. State Transitions (Vectorized)
        healthy_mask = self.state["health_state"] == 0
        degrading_mask = self.state["health_state"] == 1
        anomalous_mask = self.state["health_state"] == 2
        failed_mask = self.state["health_state"] == 3
        maint_mask = self.state["health_state"] == 4
        
        # Maintenance finishes
        finishing_maint = maint_mask & (self.rng.random(self.num_machines) < P_MAINTENANCE_FINISH)
        self.state.loc[finishing_maint, "health_state"] = 0
        self.state.loc[finishing_maint, "ground_truth_failure"] = False
        self.state.loc[finishing_maint, "Tool wear [min]"] = 0
        self.state.loc[finishing_maint, "uptime"] = 0
        
        # New transitions
        # Healthy -> Degrading
        to_degrade = healthy_mask & (self.rng.random(self.num_machines) < P_DEGRADE)
        self.state.loc[to_degrade, "health_state"] = 1
        
        # Healthy/Degrading -> Anomalous
        to_anom = (healthy_mask | degrading_mask) & (self.rng.random(self.num_machines) < P_ANOMALY)
        self.state.loc[to_anom, "health_state"] = 2
        
        # 2. Physics & Sensor Evolution
        active_mask = self.state["health_state"] <= 2
        active_count = active_mask.sum()
        
        if active_count > 0:
            # Uptime increments
            self.state.loc[active_mask, "uptime"] += 1
            
            # Tool wear (base + stochastic + degradation penalty)
            wear_rate = self.rng.uniform(0.5, 1.5, active_count)
            # Penalize degrading machines
            is_degrad = self.state.loc[active_mask, "health_state"] == 1
            wear_rate[is_degrad] *= 3.0
            
            # Assign values
            self.state.loc[active_mask, "Tool wear [min]"] += wear_rate
            
            # Air temperature (Random walk returning to base)
            drift = self.rng.normal(0, 0.1, active_count)
            new_air = self.state.loc[active_mask, "Air temperature [K]"] + drift
            # Pull towards base
            pull = (self.state.loc[active_mask, "air_temp_base"] - new_air) * 0.1
            self.state.loc[active_mask, "Air temperature [K]"] = new_air + pull
            
            # Process temperature (coupled to air temp)
            noise = self.rng.normal(0, 0.2, active_count)
            self.state.loc[active_mask, "Process temperature [K]"] = self.state.loc[active_mask, "Air temperature [K]"] + TEMP_OFFSET + noise
            
            # Rotational speed (Random walk returning to base)
            speed_drift = self.rng.normal(0, 10, active_count)
            new_speed = self.state.loc[active_mask, "Rotational speed [rpm]"] + speed_drift
            speed_pull = (self.state.loc[active_mask, "rot_speed_base"] - new_speed) * 0.1
            self.state.loc[active_mask, "Rotational speed [rpm]"] = new_speed + speed_pull
            
            # Anomalous machines get sudden torque spikes or speed drops
            is_anom_active = active_mask & (self.state["health_state"] == 2)
            if is_anom_active.sum() > 0:
                self.state.loc[is_anom_active, "Rotational speed [rpm]"] -= self.rng.uniform(50, 300, is_anom_active.sum())
            
            # Torque is strictly inversely coupled to Rotational Speed + noise
            cur_speed = self.state.loc[active_mask, "Rotational speed [rpm]"]
            t_noise = self.rng.normal(0, 1.0, active_count)
            self.state.loc[active_mask, "Torque [Nm]"] = (TORQUE_SPEED_CONST / cur_speed) + t_noise

        # 3. Ground Truth Failures (Synthetic rules simulating AI4I distributions)
        # A machine fails if tool wear is too high, torque is too extreme, OR just random.
        tw_fail = self.state["Tool wear [min]"] > self.rng.normal(210, 10, self.num_machines)
        torque_fail = self.state["Torque [Nm]"] > self.rng.normal(65, 5, self.num_machines)
        speed_fail = self.state["Rotational speed [rpm]"] < self.rng.normal(1150, 20, self.num_machines)
        rand_fail = self.rng.random(self.num_machines) < P_FAILURE_BASE
        
        new_failures = (tw_fail | torque_fail | speed_fail | rand_fail) & active_mask
        
        if new_failures.sum() > 0:
            self.state.loc[new_failures, "health_state"] = 3
            self.state.loc[new_failures, "ground_truth_failure"] = True
            self.state.loc[new_failures, "failure_count"] += 1
            
            # Reset sensors for failed machines (simulate dead machine)
            self.state.loc[new_failures, "Rotational speed [rpm]"] = 0
            self.state.loc[new_failures, "Torque [Nm]"] = 0
            self.state.loc[new_failures, "Air temperature [K]"] = 295.0
            self.state.loc[new_failures, "Process temperature [K]"] = 295.0
            
        # Failed machines move to maintenance next tick automatically in this simple model
        just_failed_mask = self.state["health_state"] == 3
        # Ensure we only move them to maintenance if they were just processed as FAILED
        # Actually they can just wait for 1 tick in FAILED, then we move them to MAINTENANCE (4)
        # We will do this explicitly:
        to_maint = failed_mask # from start of tick
        self.state.loc[to_maint, "health_state"] = 4
        
        # 4. Save to history bounding
        self._record_history()
        
    def _record_history(self):
        # We only record ML-visible features and ground truth for bounded history
        cols = ["Type", "Air temperature [K]", "Process temperature [K]", 
                "Rotational speed [rpm]", "Torque [Nm]", "Tool wear [min]", 
                "ground_truth_failure", "health_state"]
                
        # To make it compatible with ML, we rename 'machine_type' to 'Type' temporarily
        temp_df = self.state.rename(columns={"machine_type": "Type"})
        
        for idx, row in temp_df.iterrows():
            m_id = row["machine_id"]
            record = {
                "tick": self.tick_count,
                **{c: row[c] for c in cols}
            }
            self.history[m_id].append(record)
            if len(self.history[m_id]) > self.history_size:
                self.history[m_id].pop(0)

    def get_ml_features(self) -> pd.DataFrame:
        """Returns ONLY the sensor features required by the ML model."""
        cols = ["machine_type", "Air temperature [K]", "Process temperature [K]", 
                "Rotational speed [rpm]", "Torque [Nm]", "Tool wear [min]"]
        df_ml = self.state[cols].copy()
        df_ml = df_ml.rename(columns={"machine_type": "Type"})
        return df_ml

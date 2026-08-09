import pytest
import pandas as pd
from src.simulator.engine import FactorySimulator

@pytest.fixture
def sim():
    return FactorySimulator(num_machines=100, random_seed=42, history_size=5)

def test_machine_persistent_identity(sim):
    # Tick simulation
    ids_start = sim.state["machine_id"].tolist()
    sim.tick()
    ids_end = sim.state["machine_id"].tolist()
    assert ids_start == ids_end

def test_tool_wear_does_not_decrease_during_operation(sim):
    sim.tick()
    wear_t1 = sim.state["Tool wear [min]"].copy()
    
    sim.tick()
    wear_t2 = sim.state["Tool wear [min]"].copy()
    
    # Tool wear only resets to 0 during maintenance, otherwise it must be >= previous
    # Check machines not in maintenance
    not_maint = sim.state["health_state"] != 4
    assert (wear_t2[not_maint] >= wear_t1[not_maint]).all()

def test_failed_machines_halt_operation(sim):
    sim.tick()
    # Force a machine to fail and zero its sensors like the engine does
    sim.state.loc[0, "health_state"] = 3
    sim.state.loc[0, "ground_truth_failure"] = True
    sim.state.loc[0, "Rotational speed [rpm]"] = 0
    sim.state.loc[0, "Torque [Nm]"] = 0
    
    sim.tick()
    # It should transition to maintenance (4) and sensors should remain zeroed/reset
    assert sim.state.loc[0, "health_state"] == 4
    assert sim.state.loc[0, "Rotational speed [rpm]"] == 0
    assert sim.state.loc[0, "Torque [Nm]"] == 0

def test_maintenance_resets_state(sim):
    # Force maintenance
    sim.state.loc[1, "health_state"] = 4
    
    # Wait until it finishes (probabilistic, so loop until it does)
    max_ticks = 100
    for _ in range(max_ticks):
        sim.tick()
        if sim.state.loc[1, "health_state"] == 0:
            break
            
    assert sim.state.loc[1, "health_state"] == 0
    assert sim.state.loc[1, "ground_truth_failure"] == False
    # Tool wear is reset to 0, but since physics runs in the same tick, it will be >0 but <2.0
    assert sim.state.loc[1, "Tool wear [min]"] < 2.0
    assert sim.state.loc[1, "uptime"] == 1

def test_ground_truth_never_enters_ml(sim):
    ml_features = sim.get_ml_features()
    assert "ground_truth_failure" not in ml_features.columns
    assert "health_state" not in ml_features.columns
    assert "machine_id" not in ml_features.columns
    
def test_no_nan_or_inf(sim):
    sim.tick()
    ml_features = sim.get_ml_features()
    assert not ml_features.isna().any().any()
    # Check for infinity for numeric columns only
    num_cols = ml_features.select_dtypes(include=['number'])
    assert not num_cols.isin([float('inf'), float('-inf')]).any().any()

def test_ml_features_exactly_six(sim):
    ml_features = sim.get_ml_features()
    expected = {"Type", "Air temperature [K]", "Process temperature [K]", 
                "Rotational speed [rpm]", "Torque [Nm]", "Tool wear [min]"}
    assert set(ml_features.columns) == expected

import pytest
from fastapi.testclient import TestClient
import os

from src.api.app import app
from src.api.state import factory_state

client = TestClient(app)

def test_demo_mode_disabled_by_default():
    # Make sure DEMO_MODE is false or undefined
    if "DEMO_MODE" in os.environ:
        del os.environ["DEMO_MODE"]
        
    res = client.post("/api/demo/start/MACHINE_0000", json={"duration_seconds": 30})
    assert res.status_code == 400
    assert "DEMO_MODE is disabled" in res.json()["detail"]

def test_demo_mode_enabled():
    os.environ["DEMO_MODE"] = "true"
    
    # Invalid machine
    res = client.post("/api/demo/start/INVALID_MACHINE", json={"duration_seconds": 30})
    assert res.status_code == 404
    
    # Valid machine
    res = client.post("/api/demo/start/MACHINE_0001", json={"duration_seconds": 30})
    assert res.status_code == 200
    assert res.json()["status"] == "success"
    
    # Check runner state
    assert factory_state.runner.demo_machine_id == "MACHINE_0001"
    
    # Stop demo
    res = client.post("/api/demo/stop")
    assert res.status_code == 200
    assert factory_state.runner.demo_machine_id is None
    
    del os.environ["DEMO_MODE"]

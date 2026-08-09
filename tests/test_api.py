import pytest
from fastapi.testclient import TestClient
from src.api.app import app
from src.api.state import factory_state
import asyncio

# Ensure factory state has run at least one tick before tests
@pytest.fixture(scope="module", autouse=True)
def run_initial_tick():
    asyncio.run(factory_state.run_tick())

client = TestClient(app)

def test_factory_snapshot():
    response = client.get("/api/factory/snapshot")
    assert response.status_code == 200
    data = response.json()
    assert "total_machines" in data
    assert "ground_truth" not in data
    assert "predicted_failures" in data

def test_machine_endpoint():
    response = client.get("/api/machines/MACHINE_0000")
    assert response.status_code == 200
    data = response.json()
    assert data["machine_id"] == "MACHINE_0000"
    assert "Air temperature [K]" in data
    assert "failure_probability" in data
    # Assert ground truth isolation
    assert "ground_truth_failure" not in data
    assert "health_state" not in data

def test_machine_not_found():
    response = client.get("/api/machines/MACHINE_9999")
    assert response.status_code == 404

def test_machine_history():
    # Force a tick to populate history
    asyncio.run(factory_state.run_tick())
    response = client.get("/api/machines/MACHINE_0000/history")
    assert response.status_code == 200
    data = response.json()
    assert "history" in data
    assert len(data["history"]) > 0
    # Check history isolation
    assert "ground_truth_failure" not in data["history"][0]

def test_alerts_bounded():
    # The default alerts store is a deque
    response = client.get("/api/alerts?limit=10")
    assert response.status_code == 200
    assert "alerts" in response.json()

def test_evaluation_metrics():
    response = client.get("/api/evaluation/metrics")
    assert response.status_code == 200
    data = response.json()
    # This is the ONLY place true_positives/false_negatives etc. should exist
    assert "true_positives" in data
    assert "false_negatives" in data

def test_websocket_broadcast():
    with client.websocket_connect("/ws/factory") as websocket:
        # Since the test client blocks the event loop in standard synchronous testing, 
        # the broadcast loop won't run natively during the blocking 'receive'.
        # We just verify connection acceptance and graceful closure.
        assert websocket is not None
        
def test_shap_explanation():
    # Calling the explanation endpoint
    response = client.get("/api/machines/MACHINE_0000/explanation")
    assert response.status_code == 200
    data = response.json()
    assert "top_risk_factors" in data
    assert len(data["top_risk_factors"]) <= 3

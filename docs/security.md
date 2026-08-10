# Security & Privacy Boundaries

The Industrial AI Predictive Maintenance System implements strong isolation boundaries to simulate a realistic production environment where the AI models do not have access to underlying physical truth.

## 1. Ground-Truth Isolation

The system separates "observable telemetry" from "ground truth":
- **Observable Telemetry**: Sensor readings like Temperature, Torque, and Tool Wear.
- **Ground Truth**: The hidden synthetic physical state of the machine (`health_state` and `ground_truth_failure`).

**The Rule**: Ground truth is strictly isolated to the simulator engine. It is NEVER exposed to:
- The ML Pipeline during inference
- The REST API machine endpoints
- The WebSocket payload
- The Frontend Dashboard

This prevents "data leakage" and ensures that the dashboard operates exactly as it would in the real world, relying purely on the AI model's calibrated probability.

## 2. Controlled Demonstration Protection

The Controlled Demonstration Mode allows overriding sensor values to manually trigger predictions.
- **Protection**: This feature is entirely disabled by default.
- It requires the explicit environment variable `DEMO_MODE=true` to function.
- If `DEMO_MODE=false`, the API endpoints `POST /api/demo/start` and `POST /api/demo/stop` return `400 Bad Request`.
- Demo states are mathematically bounded with a hard server-side expiration (maximum 120 seconds) to prevent permanent corruption of the simulator state.

## 3. Network Boundaries

- **CORS Configuration**: The backend enforces CORS (Cross-Origin Resource Sharing). By default, it is restricted via the `ALLOWED_ORIGINS` environment variable (e.g., `http://localhost:5173`).
- **No Hardcoded Secrets**: Configuration is managed via environment variables (see `.env.example`).

## Note on Enterprise Readiness

This project is designed as a portfolio/demo system and is **not** production-hardened for public internet exposure. It lacks authentication (OAuth/JWT), authorization (RBAC), and SSL/TLS termination, which would be handled by an API Gateway or Ingress controller in a real deployment.

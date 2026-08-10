# Limitations

This project is a comprehensive technical demonstration of a predictive maintenance architecture, but it has several known limitations when compared to a physical industrial deployment.

## 1. Synthetic Environment
- **Not a Physical Digital Twin**: The digital twin is synthetic, driven by a statistical simulator. It is not tied to real-world PLCs, SCADA systems, or physical sensors.
- **Dataset Limitations**: The physics are modeled around the AI4I 2020 Predictive Maintenance dataset distribution. The simulator's degradation logic (e.g., Tool Wear linearly increasing, sudden Torque spikes) approximates industrial failure modes but is not a metallurgical or mechanical physics simulation.

## 2. Machine Learning
- **XGBoost vs. Deep Learning**: The system uses a Gradient Boosted Decision Tree (GBDT) ensemble (XGBoost). It does not use deep learning or recurrent neural networks (RNN/LSTM), which are sometimes used for temporal sequence modeling in predictive maintenance.
- **Stateless Inference**: The ML inference operates on single-tick snapshots (tabular data) rather than historical sliding windows. The simulator tracks the history, but the ML model does not.

## 3. Explainability Constraints
- **SHAP Scalability**: Exact SHAP value computation can be computationally expensive. It is calculated on-demand for individual machines rather than continuously across all 5,000 machines to maintain high-frequency telemetry performance.
- **Single-Tree Visualization**: The XGBoost decision tree visualization shows exactly *one* tree out of the 100-tree ensemble. It provides intuition into the model's logic but does not single-handedly generate the final prediction.

## 4. Controlled Demonstration
- **Linear Interpolation**: The Controlled Demonstration Mode uses a simple linear ramp to push sensor values to extreme states. This appears smoother and less stochastic than natural simulator degradation.

## 5. Infrastructure
- **Local Benchmarks**: Performance metrics reflect local synthetic benchmarks (e.g., a single machine running Python/Node) rather than a distributed Kubernetes cluster.
- **No Persistent Database**: The system runs entirely in memory. It does not use PostgreSQL, TimescaleDB, or a message broker (like Kafka/RabbitMQ). When the backend restarts, the factory state resets.
- **No Authentication**: The API and dashboard do not implement user login or role-based access control (RBAC).

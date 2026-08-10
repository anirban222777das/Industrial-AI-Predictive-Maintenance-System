# Performance Benchmarks

The system was benchmarked locally on synthetic data to validate the latency of the REST API, the efficiency of the WebSocket broadcasting, and the memory footprint of the backend.

## 1. REST API Latency

Latency was measured by hammering the `/api/machines/{id}` endpoint concurrently.

| Machine Count | p50 Latency | p95 Latency | p99 Latency |
|---------------|-------------|-------------|-------------|
| 100 Machines  | 1.94 ms     | 8.28 ms     | 15.47 ms    |
| 1,000 Machines| 1.03 ms     | 10.12 ms    | 13.98 ms    |
| 5,000 Machines| 0.78 ms     | 13.17 ms    | 13.24 ms    |

**Analysis**: The backend resolves machine details in under 2ms on average, and stays below 16ms even at the 99th percentile, regardless of total factory size. This ensures the dashboard feels instantaneous when drilling into a specific machine.

## 2. WebSocket Payload Size

The WebSocket broadcasts the entire factory's state at 2Hz. Instead of sending 5,000 full telemetry objects (which would cause massive network congestion), the backend sends a highly compressed summary containing only factory KPIs and an array of currently failing machine IDs.

| Failing Machines | Serialized Payload Size |
|------------------|-------------------------|
| 0                | 0.12 KB                 |
| 10               | 0.28 KB                 |
| 100              | 1.69 KB                 |
| 1,000            | 15.75 KB                |
| 5,000            | 78.25 KB                |

**Analysis**: Even if every single machine in a 5,000-machine factory failed simultaneously (the absolute worst-case scenario), the payload remains under 80 KB. Under normal operations (0-10 failures), the payload is less than 1 KB, ensuring minimal bandwidth usage.

## 3. Backend Memory

The backend memory footprint remains remarkably stable regardless of the simulation size, utilizing Python/NumPy vectorization.

| Machine Count | Memory Usage |
|---------------|--------------|
| 100           | ~323 MB      |
| 1,000         | ~324 MB      |
| 5,000         | ~325 MB      |

**Analysis**: The base cost of loading the FastAPI app, the XGBoost model, and the preprocessor dominates the memory footprint. Scaling the simulation from 100 to 5,000 machines adds less than 2 MB of overhead, proving the efficiency of the vectorized `pandas` DataFrame state management over object-oriented tracking.

## Note on Methodology
These are *Local Synthetic Benchmarks* run on a single machine (Apple Silicon). They represent the internal software efficiency, not necessarily the performance of a distributed cloud deployment.

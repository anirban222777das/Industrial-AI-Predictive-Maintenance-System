import asyncio
import time
import numpy as np
import httpx
import uvicorn
import json
from multiprocessing import Process
from src.api.app import app
import websockets
import psutil
import os

def run_server(num_machines):
    # This is slightly hacky but allows us to pass N to the app instance before uvicorn binds it
    import src.api.state as st
    from src.simulator.runner import FactoryRunner
    st.factory_state.runner = FactoryRunner(num_machines=num_machines)
    uvicorn.run(app, host="127.0.0.1", port=8000, log_level="error")

def measure_payload_sizes():
    print("\n--- WebSocket Payload Size Measurement ---")
    
    def generate_payload(num_failing):
        failing_machines = [f"MACHINE_{i:04d}" for i in range(num_failing)]
        return {
            "timestamp_tick": 42,
            "total_machines": 5000,
            "predicted_failures": num_failing,
            "alerts_in_queue": min(10, num_failing),
            "predicted_failing_machines": failing_machines
        }
        
    for n in [0, 10, 100, 1000, 5000]:
        payload = generate_payload(n)
        serialized = json.dumps(payload)
        size_bytes = len(serialized.encode('utf-8'))
        print(f"Predicted Failures: {n:4d} | Serialized WS Payload Size: {size_bytes / 1024:.2f} KB")

async def run_benchmark(num_machines, ticks=50):
    print(f"\n--- System Benchmark (N={num_machines}) ---")
    
    # Wait for server to boot
    await asyncio.sleep(2)
    
    rest_latencies = []
    
    async with httpx.AsyncClient() as client:
        # Measure REST latency
        async def spam_api():
            for _ in range(100):
                start = time.perf_counter()
                r = await client.get("http://127.0.0.1:8000/api/factory/snapshot")
                lat = time.perf_counter() - start
                rest_latencies.append(lat)
                await asyncio.sleep(0.05) 
                
        # Measure WS Broadcast and ticks
        ws_latencies = []
        async def listen_ws():
            async with websockets.connect("ws://127.0.0.1:8000/ws/factory") as websocket:
                try:
                    for _ in range(5): 
                        start = time.perf_counter()
                        await websocket.recv()
                        ws_latencies.append(time.perf_counter() - start)
                except websockets.ConnectionClosed:
                    pass

        start_time = time.perf_counter()
        await asyncio.gather(spam_api(), listen_ws())
        total_time = time.perf_counter() - start_time
        
    p50 = np.percentile(rest_latencies, 50) * 1000
    p95 = np.percentile(rest_latencies, 95) * 1000
    p99 = np.percentile(rest_latencies, 99) * 1000
    
    process = psutil.Process(os.getpid())
    mem_usage = process.memory_info().rss / (1024 * 1024)
    
    print(f"Total concurrent benchmark duration: {total_time:.3f} seconds")
    print(f"REST API Latency - p50: {p50:.2f} ms")
    print(f"REST API Latency - p95: {p95:.2f} ms")
    print(f"REST API Latency - p99: {p99:.2f} ms")
    print(f"WS Broadcast recv count: {len(ws_latencies)}")
    print(f"Test Process Memory: {mem_usage:.2f} MB")

def main():
    measure_payload_sizes()
    
    for n in [100, 1000, 5000]:
        server_process = Process(target=run_server, args=(n,))
        server_process.start()
        
        try:
            asyncio.run(run_benchmark(n))
        finally:
            server_process.terminate()
            server_process.join()

if __name__ == '__main__':
    main()

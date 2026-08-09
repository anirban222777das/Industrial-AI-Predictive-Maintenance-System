import time
from src.simulator.runner import FactoryRunner

def run_benchmark(n_machines, ticks=50):
    print(f"\n--- Benchmarking N={n_machines} Machines ---")
    runner = FactoryRunner(num_machines=n_machines, seed=42)
    
    start_time = time.perf_counter()
    
    inf_latencies = []
    
    for _ in range(ticks):
        # We time the tick separately to find out simulator vs total latency
        tick_start = time.perf_counter()
        runner.sim.tick()
        sim_lat = time.perf_counter() - tick_start
        
        ml_features = runner.sim.get_ml_features()
        inf_start = time.perf_counter()
        probs = runner.ml_pipeline.predict_proba(ml_features)[:, 1]
        preds = (probs >= runner.threshold).astype(int)
        inf_lat = time.perf_counter() - inf_start
        
        inf_latencies.append(inf_lat)
        
    total_time = time.perf_counter() - start_time
    
    avg_inf_latency = sum(inf_latencies) / ticks
    ticks_per_sec = ticks / total_time
    
    print(f"Total time for {ticks} ticks: {total_time:.3f} seconds")
    print(f"Throughput: {ticks_per_sec:.2f} ticks/second")
    print(f"Average ML inference latency: {avg_inf_latency*1000:.2f} ms per tick")
    print(f"Simulated machines per second: {ticks_per_sec * n_machines:,.0f} machines/sec")

def main():
    print("Starting Factory Simulator Benchmarks...")
    run_benchmark(100, 50)
    run_benchmark(1000, 50)
    run_benchmark(5000, 50)
    
if __name__ == '__main__':
    main()

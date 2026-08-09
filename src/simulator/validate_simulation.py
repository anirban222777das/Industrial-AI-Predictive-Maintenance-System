import pandas as pd
import json
import matplotlib.pyplot as plt
import seaborn as sns
import os
from src.simulator.engine import FactorySimulator

def main():
    os.makedirs('artifacts/plots/simulation', exist_ok=True)
    
    # Run the simulator for a burn-in period to generate data
    sim = FactorySimulator(num_machines=1000, random_seed=42)
    for _ in range(50):
        sim.tick()
        
    sim_data = sim.state.copy()
    
    # 1. Compare with AI4I distributions
    num_cols = ['Air temperature [K]', 'Process temperature [K]', 'Rotational speed [rpm]', 'Torque [Nm]', 'Tool wear [min]']
    
    print("--- Simulation vs AI4I Distributions ---")
    sim_stats = sim_data[num_cols].describe()
    print(sim_stats)
    
    with open('artifacts/dataset_stats.json', 'r') as f:
        ai4i_stats = json.load(f)['stats']
        
    # Validation Plots
    # 1. Distributions
    fig, axes = plt.subplots(1, 5, figsize=(20, 4))
    for i, col in enumerate(num_cols):
        sns.histplot(sim_data[col], ax=axes[i], bins=30, color='blue', alpha=0.6)
        axes[i].set_title(f"Sim: {col.split()[0]}")
    plt.tight_layout()
    plt.savefig('artifacts/plots/simulation/simulated_distributions.png')
    plt.close()
    
    # 2. Correlations
    active_mask = sim_data["health_state"] <= 2
    active_data = sim_data[active_mask]
    
    sim_corr = active_data[num_cols].corr()
    print("\n--- Simulation Correlations (Active Machines) ---")
    print(sim_corr)
    
    plt.figure(figsize=(6,5))
    sns.heatmap(sim_corr, annot=True, cmap='coolwarm', vmin=-1, vmax=1)
    plt.title("Simulation Feature Correlations (Active)")
    plt.tight_layout()
    plt.savefig('artifacts/plots/simulation/simulated_correlations.png')
    plt.close()
    
    # 3. Torque vs Rotational Speed Scatter
    plt.figure(figsize=(6,5))
    sns.scatterplot(x='Rotational speed [rpm]', y='Torque [Nm]', data=active_data, alpha=0.3)
    plt.title("Simulated Torque vs Rotational Speed (Active)")
    plt.savefig('artifacts/plots/simulation/torque_speed_scatter.png')
    plt.close()
    
    # 4. Machine Types
    type_counts = sim_data['machine_type'].value_counts(normalize=True)
    print("\n--- Simulated Machine Types ---")
    print(type_counts)
    
    # 5. Failure Rate
    failures = sim_data['ground_truth_failure'].sum()
    print(f"\n--- Simulated Failure Prevalence at Tick 50 ---")
    print(f"Failed Machines: {failures} / 1000 ({failures/1000 * 100:.2f}%)")

if __name__ == '__main__':
    main()

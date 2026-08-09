"""
Configuration and Statistical Constraints for the Factory Digital Twin Simulator.
NOTE: These parameters are SYNTHETIC ASSUMPTIONS based on the statistical properties 
of the AI4I 2020 Predictive Maintenance Dataset. They do not represent exact 
real-world physical laws.
"""

# Machine Types (Derived from AI4I)
MACHINE_TYPES = ['L', 'M', 'H']
TYPE_PROBABILITIES = [0.60, 0.30, 0.10]

# Synthetic Distributions for Initialization (Derived from AI4I stats)
DIST_MEANS = {
    "Air temperature [K]": 300.0,
    "Process temperature [K]": 310.0,
    "Rotational speed [rpm]": 1538.8,
    "Torque [Nm]": 40.0,
    "Tool wear [min]": 0.0  # Starting wear
}

DIST_STDS = {
    "Air temperature [K]": 2.0,
    "Process temperature [K]": 1.5,
    "Rotational speed [rpm]": 179.3,
    "Torque [Nm]": 10.0
}

# Physical relationships assumptions
TEMP_OFFSET = 10.0 # Process Temp is roughly Air Temp + 10K
TORQUE_SPEED_CONST = 1538.8 * 40.0 # roughly 61500

# Anomaly / Degradation probabilities (Synthetic Assumptions)
P_DEGRADE = 0.0005 # Probability to enter DEGRADING state per tick if HEALTHY
P_ANOMALY = 0.0005 # Probability to enter ANOMALOUS state per tick if HEALTHY or DEGRADING
P_FAILURE_BASE = 0.00001 # Base random failure
P_MAINTENANCE_FINISH = 0.05 # 5% chance to finish maintenance per tick

# Hidden Ground Truth Health States
HEALTH_STATES = {
    0: "HEALTHY",
    1: "DEGRADING",
    2: "ANOMALOUS",
    3: "FAILED",
    4: "MAINTENANCE"
}

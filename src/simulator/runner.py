import joblib
import pandas as pd
import numpy as np
import time
import json
import shap
from .engine import FactorySimulator

class FactoryRunner:
    def __init__(self, num_machines=1000, seed=42):
        self.sim = FactorySimulator(num_machines=num_machines, random_seed=seed, history_size=5)
        
        # Demo state
        self.demo_machine_id = None
        self.demo_end_tick = 0
        self.demo_start_tick = 0
        
        # Load locked ML pipeline
        self.ml_pipeline = joblib.load('artifacts/models/locked_xgboost_pipeline.joblib')
        
        with open('artifacts/models/locked_config.json', 'r') as f:
            self.config = json.load(f)
            
        self.threshold = self.config['locked_threshold']
        
        # We need the preprocessor and base estimator for on-demand SHAP and tree visualization
        self.preprocessor = self.ml_pipeline.named_steps['preprocessor']
        self.calibrator = self.ml_pipeline.named_steps['classifier']
        self.base_xgb = self.calibrator.calibrated_classifiers_[0].estimator
        
        # Try to initialize SHAP
        try:
            self.explainer = shap.TreeExplainer(self.base_xgb)
            self.use_tree_explainer = True
        except Exception as e:
            def model_predict(data):
                return self.base_xgb.predict(data, output_margin=True)
            dummy_bg = np.zeros((1, 8)) 
            self.explainer = shap.Explainer(model_predict, dummy_bg)
            self.use_tree_explainer = False
            
        self._get_feature_names()
        
    def _get_feature_names(self):
        cat_encoder = self.preprocessor.named_transformers_['cat']
        cat_out_cols = cat_encoder.get_feature_names_out(['Type'])
        num_cols = ['Air temperature [K]', 'Process temperature [K]', 'Rotational speed [rpm]', 'Torque [Nm]', 'Tool wear [min]']
        self.feature_names = num_cols + list(cat_out_cols)
        
    def start_demo(self, machine_id: str, duration_ticks: int):
        self.demo_machine_id = machine_id
        self.demo_start_tick = self.sim.tick_count
        self.demo_end_tick = self.sim.tick_count + duration_ticks

    def stop_demo(self):
        self.demo_machine_id = None
        
    def get_shap_explanation(self, machine_features: pd.DataFrame) -> dict:
        """On-demand SHAP explanation for a single machine."""
        trans = self.preprocessor.transform(machine_features)
        shap_values = self.explainer(trans)
        
        contributions = shap_values.values[0]
        
        factors = []
        for fname, val in zip(self.feature_names, contributions):
            factors.append({
                "feature": fname,
                "impact": float(val),
                "direction": "increases_risk" if val > 0 else "decreases_risk"
            })
            
        factors_sorted = sorted(factors, key=lambda x: abs(x['impact']), reverse=True)
        return {
            "top_risk_factors": [f for f in factors_sorted if f['direction'] == 'increases_risk'][:3],
            "protective_factors": [f for f in factors_sorted if f['direction'] == 'decreases_risk'][:3],
            "note": "SHAP explains pre-calibrated XGBoost margin."
        }

    def run_tick(self) -> dict:
        # 1. Advance physics simulator (ground truth)
        self.sim.tick()
        
        # 1b. Inject Controlled Demonstration override if active
        if self.demo_machine_id:
            if self.sim.tick_count > self.demo_end_tick:
                self.demo_machine_id = None
            else:
                progress = min(1.0, (self.sim.tick_count - self.demo_start_tick) / max(1, self.demo_end_tick - self.demo_start_tick))
                mask = self.sim.state["machine_id"] == self.demo_machine_id
                
                # Smoothly interpolate observable features to known critical values
                # Target: Tool Wear=240, Torque=65, Speed=1400, Air=300, Process=310
                # We do NOT touch health_state or ground_truth_failure.
                base_wear = self.sim.state.loc[mask, "Tool wear [min]"].values[0]
                self.sim.state.loc[mask, "Tool wear [min]"] = max(base_wear, 200.0 + (progress * 40.0))
                self.sim.state.loc[mask, "Torque [Nm]"] = 55.0 + (progress * 10.0)
                self.sim.state.loc[mask, "Rotational speed [rpm]"] = 1450.0 - (progress * 50.0)
                self.sim.state.loc[mask, "Air temperature [K]"] = 298.0 + (progress * 2.0)
                self.sim.state.loc[mask, "Process temperature [K]"] = 308.0 + (progress * 2.0)
                
        # 2. Extract ML features ONLY
        ml_features = self.sim.get_ml_features()
        
        # 3. Predict Failure (Vectorized)
        start_inf = time.perf_counter()
        probs = self.ml_pipeline.predict_proba(ml_features)[:, 1]
        preds = (probs >= self.threshold).astype(int)
        inf_latency = time.perf_counter() - start_inf
        
        # Store predictions in state for easy tracking (this is the ML view)
        self.sim.state["ml_probability"] = probs
        self.sim.state["ml_prediction"] = preds
        
        # Compute metrics
        actuals = self.sim.state["ground_truth_failure"].astype(int)
        
        tp = ((preds == 1) & (actuals == 1)).sum()
        fp = ((preds == 1) & (actuals == 0)).sum()
        tn = ((preds == 0) & (actuals == 0)).sum()
        fn = ((preds == 0) & (actuals == 1)).sum()
        
        health_counts = self.sim.state["health_state"].value_counts().to_dict()
        
        metrics = {
            "tick": self.sim.tick_count,
            "total_machines": self.sim.num_machines,
            "healthy": health_counts.get(0, 0),
            "degrading": health_counts.get(1, 0),
            "anomalous": health_counts.get(2, 0),
            "failed": health_counts.get(3, 0),
            "maintenance": health_counts.get(4, 0),
            "predicted_failures": int(preds.sum()),
            "actual_failures": int(actuals.sum()),
            "tp": int(tp),
            "fp": int(fp),
            "tn": int(tn),
            "fn": int(fn),
            "inference_latency_sec": inf_latency
        }
        return metrics

if __name__ == '__main__':
    runner = FactoryRunner(1000)
    for _ in range(5):
        m = runner.run_tick()
        print(f"Tick {m['tick']}: Failed={m['actual_failures']} | Pred={m['predicted_failures']} | FP={m['fp']} | FN={m['fn']}")

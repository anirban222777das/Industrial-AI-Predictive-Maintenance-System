import pandas as pd
import numpy as np
import joblib
import json
import os
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
import shap

# Helper to get feature names safely
def get_feature_names(preprocessor, cat_cols, num_cols):
    cat_encoder = preprocessor.named_transformers_['cat']
    cat_out_cols = cat_encoder.get_feature_names_out(cat_cols)
    return num_cols + list(cat_out_cols)

def explain_machine(machine_data_transformed, explainer, feature_names, base_xgb, calibrator, original_row, threshold=0.31):
    # machine_data_transformed should be 2D array: (1, n_features)
    shap_values = explainer(machine_data_transformed)
    
    # Raw XGB prediction (margin or probability depending on objective, default is margin for TreeExplainer on XGBoost logloss)
    # To get probability from base_xgb directly:
    raw_output = float(base_xgb.predict_proba(machine_data_transformed)[0, 1])
    
    # Calibrated probability
    calibrated_prob = float(calibrator.predict_proba(machine_data_transformed)[0, 1])
    
    prediction = 1 if calibrated_prob >= threshold else 0
    
    # Extract SHAP contributions
    contributions = shap_values.values[0]
    
    factors = []
    for fname, val in zip(feature_names, contributions):
        factors.append({
            "feature": fname,
            "impact": float(val),
            "direction": "increases_risk" if val > 0 else "decreases_risk"
        })
    
    factors_sorted = sorted(factors, key=lambda x: abs(x['impact']), reverse=True)
    
    top_risk = [f for f in factors_sorted if f['direction'] == 'increases_risk']
    protective = [f for f in factors_sorted if f['direction'] == 'decreases_risk']
    
    explanation = {
        "machine_id": f"MACHINE_{original_row['UDI']}",
        "raw_xgboost_prob": raw_output,
        "failure_probability": calibrated_prob,
        "threshold": threshold,
        "prediction": prediction,
        "actual": int(original_row['Machine failure']),
        "top_risk_factors": top_risk[:3],
        "protective_factors": protective[:3]
    }
    return explanation, factors_sorted

def main():
    os.makedirs('artifacts/plots/shap', exist_ok=True)
    os.makedirs('artifacts/explanations', exist_ok=True)
    
    # 1. Load data and recreate Validation split
    df = pd.read_csv('data/raw/ai4i2020.csv')
    drop_cols = ['UDI', 'Product ID', 'TWF', 'HDF', 'PWF', 'OSF', 'RNF', 'Machine failure']
    X = df.drop(columns=drop_cols)
    y = df['Machine failure']
    
    X_train_full, X_test, y_train_full, y_test, idx_train_full, idx_test = train_test_split(
        X, y, df.index, test_size=0.20, random_state=42, stratify=y
    )
    X_train, X_val, y_train, y_val, idx_train, idx_val = train_test_split(
        X_train_full, y_train_full, idx_train_full, test_size=0.20, random_state=42, stratify=y_train_full
    )
    
    # 2. Load Locked System
    with open('artifacts/models/locked_config.json', 'r') as f:
        config = json.load(f)
    locked_threshold = config['locked_threshold']
    locked_pipeline = joblib.load('artifacts/models/locked_xgboost_pipeline.joblib')
    
    preprocessor = locked_pipeline.named_steps['preprocessor']
    calibrator = locked_pipeline.named_steps['classifier'] 
    # CalibratedClassifierCV wraps the estimator. If cv='prefit', it's estimator, if cv=5, it's a list of calibrated_classifiers_
    # To use TreeExplainer, we extract the base estimator. Since we used cv=5, calibrator has calibrated_classifiers_.
    # We can just extract the base estimator from the first calibrated classifier. They are identical architectures.
    # Actually, we can use the `estimator` property if available, but for SHAP, picking the first fitted one is acceptable for global insight,
    # OR we can just re-load the uncalibrated base_xgb if we saved it. 
    # Let's extract the first fitted base estimator:
    base_xgb = calibrator.calibrated_classifiers_[0].estimator
    
    # 3. Transform Validation Data
    X_val_trans = preprocessor.transform(X_val)
    feature_names = get_feature_names(preprocessor, ['Type'], ['Air temperature [K]', 'Process temperature [K]', 'Rotational speed [rpm]', 'Torque [Nm]', 'Tool wear [min]'])
    
    # 4. Initialize SHAP Explainer
    try:
        # Try TreeExplainer (might fail on XGBoost 3.2+)
        explainer = shap.TreeExplainer(base_xgb)
        shap_values = explainer(X_val_trans)
    except Exception as e:
        print(f"TreeExplainer failed ({e}). Falling back to ExactExplainer (using log-odds margin).")
        # Use margin prediction to mimic TreeExplainer
        def model_predict(data):
            return base_xgb.predict(data, output_margin=True)
        # Background dataset for exact/permutation explainer
        background = shap.sample(X_train_trans, 100) if 'X_train_trans' in locals() else X_val_trans[:100]
        explainer = shap.Explainer(model_predict, background)
        # Explain a smaller sample if it's too slow, but exact explainer on 1600x10 is fast enough
        shap_values = explainer(X_val_trans[:300]) # Sample for global plots to save time
        
    shap_values.feature_names = feature_names
    
    # 5. Global Plots
    # Beeswarm
    plt.figure()
    shap.plots.beeswarm(shap_values, show=False)
    plt.tight_layout()
    plt.savefig('artifacts/plots/shap/beeswarm.png')
    plt.close()
    
    # Bar plot
    plt.figure()
    shap.plots.bar(shap_values, show=False)
    plt.tight_layout()
    plt.savefig('artifacts/plots/shap/bar_plot.png')
    plt.close()
    
    # Dependence plots
    for feature in ['Torque [Nm]', 'Rotational speed [rpm]', 'Tool wear [min]', 'Air temperature [K]', 'Process temperature [K]']:
        plt.figure()
        shap.plots.scatter(shap_values[:, feature], color=shap_values, show=False)
        plt.tight_layout()
        plt.savefig(f'artifacts/plots/shap/dependence_{feature.split()[0]}.png')
        plt.close()
        
    # 6. Find TP, TN, FP, FN
    val_calib_probs = calibrator.predict_proba(X_val_trans)[:, 1]
    val_preds = (val_calib_probs >= locked_threshold).astype(int)
    
    tp_idx, tn_idx, fp_idx, fn_idx = [], [], [], []
    for i, (pred, actual) in enumerate(zip(val_preds, y_val)):
        if pred == 1 and actual == 1: tp_idx.append(i)
        elif pred == 0 and actual == 0: tn_idx.append(i)
        elif pred == 1 and actual == 0: fp_idx.append(i)
        elif pred == 0 and actual == 1: fn_idx.append(i)
        
    # 7. Local Explanations
    examples = {
        'TP': tp_idx[0] if tp_idx else None,
        'TN': tn_idx[0] if tn_idx else None,
        'FP': fp_idx[0] if fp_idx else None,
        'FN': fn_idx[0] if fn_idx else None
    }
    
    local_explanations = {}
    for case, i in examples.items():
        if i is not None:
            original_row = df.loc[idx_val[i]]
            trans_row = X_val_trans[i:i+1]
            explanation, _ = explain_machine(trans_row, explainer, feature_names, base_xgb, calibrator, original_row, locked_threshold)
            local_explanations[case] = explanation
            
            with open(f'artifacts/explanations/{case}_explanation.json', 'w') as f:
                json.dump(explanation, f, indent=4)
                
    # 8. Post-Hoc Analysis of FP and FN
    fp_rows = df.loc[idx_val[fp_idx]]
    fn_rows = df.loc[idx_val[fn_idx]]
    
    fp_probs = val_calib_probs[fp_idx]
    fn_probs = val_calib_probs[fn_idx]
    
    print(f"Total FPs in Val: {len(fp_idx)}")
    print(f"Total FNs in Val: {len(fn_idx)}")
    
    print("\n--- False Negatives Post-Hoc Analysis ---")
    failure_modes = ['TWF', 'HDF', 'PWF', 'OSF', 'RNF']
    for j, (idx, row) in enumerate(fn_rows.iterrows()):
        modes = [m for m in failure_modes if row[m] == 1]
        print(f"FN {j+1}: Prob={fn_probs[j]:.3f}, Actual Modes={modes}")
        # Let's check SHAP for FN 1
        if j == 0:
            exp, _ = explain_machine(X_val_trans[fn_idx[j]:fn_idx[j]+1], explainer, feature_names, base_xgb, calibrator, row, locked_threshold)
            print("  Top SHAP Risk Factor:", exp['top_risk_factors'])
            print("  Top SHAP Protective Factor:", exp['protective_factors'])

    print("\n--- False Positives Post-Hoc Analysis ---")
    for j, (idx, row) in enumerate(fp_rows.iterrows()):
        if j >= 3: break # just sample a few
        print(f"FP {j+1}: Prob={fp_probs[j]:.3f}")
        exp, _ = explain_machine(X_val_trans[fp_idx[j]:fp_idx[j]+1], explainer, feature_names, base_xgb, calibrator, row, locked_threshold)
        print("  Top SHAP Risk Factor:", exp['top_risk_factors'])

    print("\nSuccessfully generated SHAP explanations and plots.")

if __name__ == '__main__':
    main()

import pandas as pd
import numpy as np
import joblib
import json
import os
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier
from sklearn.calibration import CalibratedClassifierCV, CalibrationDisplay
from sklearn.metrics import (
    precision_score, recall_score, f1_score, accuracy_score,
    roc_auc_score, average_precision_score, confusion_matrix,
    brier_score_loss, precision_recall_curve
)
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

def evaluate_thresholds(y_true, probas):
    thresholds = np.arange(0.01, 1.00, 0.01)
    results = []
    for t in thresholds:
        preds = (probas >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true, preds, labels=[0, 1]).ravel()
        p = precision_score(y_true, preds, zero_division=0)
        r = recall_score(y_true, preds, zero_division=0)
        f = f1_score(y_true, preds, zero_division=0)
        results.append({
            'Threshold': t, 'TP': tp, 'FP': fp, 'TN': tn, 'FN': fn,
            'Precision': p, 'Recall': r, 'F1': f
        })
    df_res = pd.DataFrame(results)
    
    f1_opt = df_res.loc[df_res['F1'].idxmax()]
    
    hp_opts = df_res[df_res['Precision'] >= 0.90]
    high_prec = hp_opts.sort_values(by='Recall', ascending=False).iloc[0] if not hp_opts.empty else df_res.loc[df_res['Precision'].idxmax()]
    
    hr_opts = df_res[df_res['Recall'] >= 0.80]
    high_rec = hr_opts.sort_values(by='Precision', ascending=False).iloc[0] if not hr_opts.empty else df_res.loc[df_res['Recall'].idxmax()]
    
    return df_res, f1_opt, high_prec, high_rec

def evaluate_metrics(y_true, y_pred, y_proba):
    return {
        'Precision': float(precision_score(y_true, y_pred, zero_division=0)),
        'Recall': float(recall_score(y_true, y_pred, zero_division=0)),
        'F1': float(f1_score(y_true, y_pred, zero_division=0)),
        'Accuracy': float(accuracy_score(y_true, y_pred)),
        'ROC-AUC': float(roc_auc_score(y_true, y_proba)),
        'PR-AUC': float(average_precision_score(y_true, y_proba)),
        'Brier': float(brier_score_loss(y_true, y_proba))
    }

def main():
    # 1. Load dataset
    df = pd.read_csv('data/raw/ai4i2020.csv')
    drop_cols = ['UDI', 'Product ID', 'TWF', 'HDF', 'PWF', 'OSF', 'RNF', 'Machine failure']
    X = df.drop(columns=drop_cols)
    y = df['Machine failure']
    
    # 2. Split dataset correctly (Train/Val/Test)
    X_train_full, X_test, y_train_full, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    
    # Split original train into new Train (80%) and Val (20%)
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_full, y_train_full, test_size=0.20, random_state=42, stratify=y_train_full
    )
    
    print("--- 2. Dataset Distributions ---")
    print(f"Total: {len(X)}")
    print(f"Train (64%): {len(X_train)} (Class 1: {y_train.sum()}, {(y_train.sum()/len(y_train)):.4f})")
    print(f"Val (16%):   {len(X_val)} (Class 1: {y_val.sum()}, {(y_val.sum()/len(y_val)):.4f})")
    print(f"Test (20%):  {len(X_test)} (Class 1: {y_test.sum()}, {(y_test.sum()/len(y_test)):.4f})")
    
    # 3. Create Preprocessor Pipeline fitted ONLY on new Train
    cat_cols = ['Type']
    num_cols = ['Air temperature [K]', 'Process temperature [K]', 'Rotational speed [rpm]', 'Torque [Nm]', 'Tool wear [min]']
    
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), num_cols),
            ('cat', OneHotEncoder(sparse_output=False), cat_cols)
        ]
    )
    
    X_train_trans = preprocessor.fit_transform(X_train)
    X_val_trans = preprocessor.transform(X_val)
    X_test_trans = preprocessor.transform(X_test)
    
    # 4. Standard XGBoost Base Model
    base_xgb = XGBClassifier(
        n_estimators=100, max_depth=6, learning_rate=0.1,
        subsample=0.8, colsample_bytree=0.8, reg_lambda=1,
        random_state=42, n_jobs=-1, eval_metric='logloss', scale_pos_weight=1
    )
    
    base_xgb.fit(X_train_trans, y_train)
    
    # 5. Generate validation probabilities for Uncalibrated model
    val_proba_uncal = base_xgb.predict_proba(X_val_trans)[:, 1]
    
    # 6. Evaluate exploratory thresholds on Validation (Uncalibrated)
    df_res_uncal, f1_uncal, hp_uncal, hr_uncal = evaluate_thresholds(y_val, val_proba_uncal)
    
    print("\n--- 7. Uncalibrated XGB Operating Points on Validation ---")
    print(f"F1 Optimal: Thresh={f1_uncal['Threshold']:.2f}, F1={f1_uncal['F1']:.3f}, P={f1_uncal['Precision']:.3f}, R={f1_uncal['Recall']:.3f}")
    
    # 10. Calibration models
    print("\nFitting Calibration Models on Training Data via CV...")
    sig_calibrator = CalibratedClassifierCV(base_xgb, method='sigmoid', cv=5)
    sig_calibrator.fit(X_train_trans, y_train)
    val_proba_sig = sig_calibrator.predict_proba(X_val_trans)[:, 1]
    
    iso_calibrator = CalibratedClassifierCV(base_xgb, method='isotonic', cv=5)
    iso_calibrator.fit(X_train_trans, y_train)
    val_proba_iso = iso_calibrator.predict_proba(X_val_trans)[:, 1]
    
    # 11 & 12. Evaluate Calibration Methods on Validation Set
    def calib_metrics(y_v, probas):
        return {
            'Brier': brier_score_loss(y_v, probas),
            'PR-AUC': average_precision_score(y_v, probas),
            'ROC-AUC': roc_auc_score(y_v, probas)
        }
        
    res_cal_uncal = calib_metrics(y_val, val_proba_uncal)
    res_cal_sig = calib_metrics(y_val, val_proba_sig)
    res_cal_iso = calib_metrics(y_val, val_proba_iso)
    
    print("\n--- 12. Calibration Comparison on Validation Set ---")
    print(f"Uncalibrated: Brier={res_cal_uncal['Brier']:.5f}, PR-AUC={res_cal_uncal['PR-AUC']:.4f}, ROC-AUC={res_cal_uncal['ROC-AUC']:.4f}")
    print(f"Sigmoid:      Brier={res_cal_sig['Brier']:.5f}, PR-AUC={res_cal_sig['PR-AUC']:.4f}, ROC-AUC={res_cal_sig['ROC-AUC']:.4f}")
    print(f"Isotonic:     Brier={res_cal_iso['Brier']:.5f}, PR-AUC={res_cal_iso['PR-AUC']:.4f}, ROC-AUC={res_cal_iso['ROC-AUC']:.4f}")
    
    # 13. Calibration Plots
    os.makedirs('artifacts/plots/calibration', exist_ok=True)
    os.makedirs('artifacts/metrics/validation', exist_ok=True)
    os.makedirs('artifacts/metrics/final', exist_ok=True)
    os.makedirs('artifacts/models', exist_ok=True)
    
    # Reliability diagram
    plt.figure(figsize=(8,6))
    CalibrationDisplay.from_predictions(y_val, val_proba_uncal, n_bins=10, name='Uncalibrated', ax=plt.gca())
    CalibrationDisplay.from_predictions(y_val, val_proba_sig, n_bins=10, name='Sigmoid', ax=plt.gca())
    CalibrationDisplay.from_predictions(y_val, val_proba_iso, n_bins=10, name='Isotonic', ax=plt.gca())
    plt.title('Reliability Diagram (Validation Set)')
    plt.savefig('artifacts/plots/calibration/reliability_diagram.png')
    plt.close()
    
    # Probability Distributions
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    sns.histplot(val_proba_uncal[y_val==0], color='blue', alpha=0.5, label='Normal', ax=axes[0], bins=30)
    sns.histplot(val_proba_uncal[y_val==1], color='red', alpha=0.5, label='Failure', ax=axes[0], bins=30)
    axes[0].set_title('Uncalibrated')
    axes[0].legend()
    
    sns.histplot(val_proba_sig[y_val==0], color='blue', alpha=0.5, label='Normal', ax=axes[1], bins=30)
    sns.histplot(val_proba_sig[y_val==1], color='red', alpha=0.5, label='Failure', ax=axes[1], bins=30)
    axes[1].set_title('Sigmoid Calibrated')
    axes[1].legend()
    
    sns.histplot(val_proba_iso[y_val==0], color='blue', alpha=0.5, label='Normal', ax=axes[2], bins=30)
    sns.histplot(val_proba_iso[y_val==1], color='red', alpha=0.5, label='Failure', ax=axes[2], bins=30)
    axes[2].set_title('Isotonic Calibrated')
    axes[2].legend()
    plt.tight_layout()
    plt.savefig('artifacts/plots/calibration/prob_distributions.png')
    plt.close()

    # 14. Select calibration method
    best_method = 'isotonic' if res_cal_iso['Brier'] < res_cal_sig['Brier'] else 'sigmoid'
    if res_cal_uncal['Brier'] < min(res_cal_iso['Brier'], res_cal_sig['Brier']):
        best_method = 'uncalibrated'
    
    print(f"\n--- 14. Selected Calibration Method: {best_method.upper()} ---")
    
    if best_method == 'isotonic':
        best_calibrator = iso_calibrator
        best_val_proba = val_proba_iso
    elif best_method == 'sigmoid':
        best_calibrator = sig_calibrator
        best_val_proba = val_proba_sig
    else:
        best_calibrator = base_xgb
        best_val_proba = val_proba_uncal
        
    # 15. Threshold selection on validation using calibrated probabilities
    df_res_cal, f1_cal, hp_cal, hr_cal = evaluate_thresholds(y_val, best_val_proba)
    print("\n--- 15. Calibrated XGB Operating Points on Validation ---")
    print(f"F1 Optimal: Thresh={f1_cal['Threshold']:.2f}, P={f1_cal['Precision']:.3f}, R={f1_cal['Recall']:.3f}, F1={f1_cal['F1']:.3f}, FP={f1_cal['FP']}, FN={f1_cal['FN']}")
    print(f"High Prec:  Thresh={hp_cal['Threshold']:.2f}, P={hp_cal['Precision']:.3f}, R={hp_cal['Recall']:.3f}, F1={hp_cal['F1']:.3f}, FP={hp_cal['FP']}, FN={hp_cal['FN']}")
    print(f"High Reca:  Thresh={hr_cal['Threshold']:.2f}, P={hr_cal['Precision']:.3f}, R={hr_cal['Recall']:.3f}, F1={hr_cal['F1']:.3f}, FP={hr_cal['FP']}, FN={hr_cal['FN']}")
    
    # Save validation metrics
    df_res_cal.to_csv('artifacts/metrics/validation/calibrated_thresholds.csv', index=False)
    
    # 16. Lock the system
    locked_threshold = f1_cal['Threshold']
    locked_pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('classifier', best_calibrator)
    ])
    
    joblib.dump(locked_pipeline, 'artifacts/models/locked_xgboost_pipeline.joblib')
    
    config = {
        'model': 'Standard XGBoost',
        'calibration': best_method,
        'locked_threshold': float(locked_threshold)
    }
    with open('artifacts/models/locked_config.json', 'w') as f:
        json.dump(config, f, indent=4)
        
    # 17. FINAL TEST EVALUATION
    # Untouched test set
    test_proba_final = locked_pipeline.predict_proba(X_test)[:, 1]
    test_pred_final = (test_proba_final >= locked_threshold).astype(int)
    
    final_metrics = evaluate_metrics(y_test, test_pred_final, test_proba_final)
    tn_f, fp_f, fn_f, tp_f = confusion_matrix(y_test, test_pred_final, labels=[0, 1]).ravel()
    final_metrics['TP'] = int(tp_f)
    final_metrics['FP'] = int(fp_f)
    final_metrics['TN'] = int(tn_f)
    final_metrics['FN'] = int(fn_f)
    
    with open('artifacts/metrics/final/final_test_metrics.json', 'w') as f:
        json.dump(final_metrics, f, indent=4)
        
    print("\n--- 17 & 18. FINAL UNTOUCHED TEST EVALUATION ---")
    print(json.dumps(final_metrics, indent=4))

if __name__ == '__main__':
    main()

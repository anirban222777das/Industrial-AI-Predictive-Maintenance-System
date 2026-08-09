import pandas as pd
import numpy as np
import joblib
import os
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import precision_score, recall_score, f1_score, confusion_matrix

def main():
    # Load dataset
    df = pd.read_csv('data/raw/ai4i2020.csv')
    drop_cols = ['UDI', 'Product ID', 'TWF', 'HDF', 'PWF', 'OSF', 'RNF', 'Machine failure']
    X = df.drop(columns=drop_cols)
    y = df['Machine failure']
    
    # We only need the test set for this exploratory analysis
    from sklearn.model_selection import train_test_split
    _, X_test, _, y_test = train_test_split(X, y, test_size=0.20, random_state=42, stratify=y)
    
    # Load XGBoost models
    xgb_standard = joblib.load('artifacts/models/xgboost_standard.joblib')
    xgb_balanced = joblib.load('artifacts/models/xgboost_balanced.joblib')
    
    # Get probabilities
    proba_std = xgb_standard.predict_proba(X_test)[:, 1]
    proba_bal = xgb_balanced.predict_proba(X_test)[:, 1]
    
    thresholds = np.arange(0.01, 1.00, 0.01)
    
    results = []
    
    for t in thresholds:
        # Standard
        pred_std = (proba_std >= t).astype(int)
        tn_std, fp_std, fn_std, tp_std = confusion_matrix(y_test, pred_std, labels=[0, 1]).ravel()
        p_std = precision_score(y_test, pred_std, zero_division=0)
        r_std = recall_score(y_test, pred_std, zero_division=0)
        f_std = f1_score(y_test, pred_std, zero_division=0)
        
        results.append({
            'Model': 'Standard XGB',
            'Threshold': t,
            'TP': tp_std, 'FP': fp_std, 'TN': tn_std, 'FN': fn_std,
            'Precision': p_std, 'Recall': r_std, 'F1': f_std
        })
        
        # Balanced
        pred_bal = (proba_bal >= t).astype(int)
        tn_bal, fp_bal, fn_bal, tp_bal = confusion_matrix(y_test, pred_bal, labels=[0, 1]).ravel()
        p_bal = precision_score(y_test, pred_bal, zero_division=0)
        r_bal = recall_score(y_test, pred_bal, zero_division=0)
        f_bal = f1_score(y_test, pred_bal, zero_division=0)
        
        results.append({
            'Model': 'Imbalance XGB',
            'Threshold': t,
            'TP': tp_bal, 'FP': fp_bal, 'TN': tn_bal, 'FN': fn_bal,
            'Precision': p_bal, 'Recall': r_bal, 'F1': f_bal
        })
        
    df_res = pd.DataFrame(results)
    
    os.makedirs('artifacts/metrics', exist_ok=True)
    os.makedirs('artifacts/plots/thresholds', exist_ok=True)
    df_res.to_csv('artifacts/metrics/threshold_analysis.csv', index=False)
    
    df_std = df_res[df_res['Model'] == 'Standard XGB']
    df_bal = df_res[df_res['Model'] == 'Imbalance XGB']
    
    # Operating Points for Standard XGB
    f1_opt_std = df_std.loc[df_std['F1'].idxmax()]
    high_prec_std = df_std[df_std['Precision'] >= 0.90].sort_values(by='Recall', ascending=False).iloc[0]
    high_rec_std = df_std[df_std['Recall'] >= 0.80].sort_values(by='Precision', ascending=False).iloc[0]
    
    # Operating Points for Imbalance XGB
    f1_opt_bal = df_bal.loc[df_bal['F1'].idxmax()]
    
    hp_bal_opts = df_bal[df_bal['Precision'] >= 0.90]
    high_prec_bal = hp_bal_opts.sort_values(by='Recall', ascending=False).iloc[0] if not hp_bal_opts.empty else df_bal.loc[df_bal['Precision'].idxmax()]
    
    hr_bal_opts = df_bal[df_bal['Recall'] >= 0.80]
    high_rec_bal = hr_bal_opts.sort_values(by='Precision', ascending=False).iloc[0] if not hr_bal_opts.empty else df_bal.loc[df_bal['Recall'].idxmax()]

    print("--- Operating Points: Standard XGB ---")
    print(f"F1 Optimal: Thresh={f1_opt_std['Threshold']:.2f}, P={f1_opt_std['Precision']:.3f}, R={f1_opt_std['Recall']:.3f}, F1={f1_opt_std['F1']:.3f}, FP={f1_opt_std['FP']}, FN={f1_opt_std['FN']}")
    print(f">=90% Prec: Thresh={high_prec_std['Threshold']:.2f}, P={high_prec_std['Precision']:.3f}, R={high_prec_std['Recall']:.3f}, F1={high_prec_std['F1']:.3f}, FP={high_prec_std['FP']}, FN={high_prec_std['FN']}")
    print(f">=80% Reca: Thresh={high_rec_std['Threshold']:.2f}, P={high_rec_std['Precision']:.3f}, R={high_rec_std['Recall']:.3f}, F1={high_rec_std['F1']:.3f}, FP={high_rec_std['FP']}, FN={high_rec_std['FN']}")
    
    print("\n--- Operating Points: Imbalance XGB ---")
    print(f"F1 Optimal: Thresh={f1_opt_bal['Threshold']:.2f}, P={f1_opt_bal['Precision']:.3f}, R={f1_opt_bal['Recall']:.3f}, F1={f1_opt_bal['F1']:.3f}, FP={f1_opt_bal['FP']}, FN={f1_opt_bal['FN']}")
    print(f">=90% Prec: Thresh={high_prec_bal['Threshold']:.2f}, P={high_prec_bal['Precision']:.3f}, R={high_prec_bal['Recall']:.3f}, F1={high_prec_bal['F1']:.3f}, FP={high_prec_bal['FP']}, FN={high_prec_bal['FN']}")
    print(f">=80% Reca: Thresh={high_rec_bal['Threshold']:.2f}, P={high_rec_bal['Precision']:.3f}, R={high_rec_bal['Recall']:.3f}, F1={high_rec_bal['F1']:.3f}, FP={high_rec_bal['FP']}, FN={high_rec_bal['FN']}")

    # Plots
    # A. Threshold vs Precision
    plt.figure(figsize=(8,6))
    plt.plot(df_std['Threshold'], df_std['Precision'], label='Standard XGB')
    plt.plot(df_bal['Threshold'], df_bal['Precision'], label='Imbalance XGB')
    plt.xlabel('Threshold')
    plt.ylabel('Precision')
    plt.title('Threshold vs Precision')
    plt.legend()
    plt.grid(True)
    plt.savefig('artifacts/plots/thresholds/thresh_vs_precision.png')
    plt.close()

    # B. Threshold vs Recall
    plt.figure(figsize=(8,6))
    plt.plot(df_std['Threshold'], df_std['Recall'], label='Standard XGB')
    plt.plot(df_bal['Threshold'], df_bal['Recall'], label='Imbalance XGB')
    plt.xlabel('Threshold')
    plt.ylabel('Recall')
    plt.title('Threshold vs Recall')
    plt.legend()
    plt.grid(True)
    plt.savefig('artifacts/plots/thresholds/thresh_vs_recall.png')
    plt.close()

    # C. Threshold vs F1
    plt.figure(figsize=(8,6))
    plt.plot(df_std['Threshold'], df_std['F1'], label='Standard XGB')
    plt.plot(df_bal['Threshold'], df_bal['F1'], label='Imbalance XGB')
    plt.xlabel('Threshold')
    plt.ylabel('F1 Score')
    plt.title('Threshold vs F1')
    plt.legend()
    plt.grid(True)
    plt.savefig('artifacts/plots/thresholds/thresh_vs_f1.png')
    plt.close()

    # D. Precision vs Recall
    plt.figure(figsize=(8,6))
    plt.plot(df_std['Recall'], df_std['Precision'], label='Standard XGB')
    plt.plot(df_bal['Recall'], df_bal['Precision'], label='Imbalance XGB')
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title('Precision vs Recall')
    plt.legend()
    plt.grid(True)
    plt.savefig('artifacts/plots/thresholds/precision_vs_recall.png')
    plt.close()

if __name__ == '__main__':
    main()

import pandas as pd
import numpy as np
import joblib
import json
import os
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    precision_score, recall_score, f1_score, accuracy_score,
    roc_auc_score, average_precision_score, confusion_matrix,
    precision_recall_curve
)
from sklearn.model_selection import train_test_split

def main():
    # Load dataset
    df = pd.read_csv('data/raw/ai4i2020.csv')
    drop_cols = ['UDI', 'Product ID', 'TWF', 'HDF', 'PWF', 'OSF', 'RNF', 'Machine failure']
    X = df.drop(columns=drop_cols)
    y = df['Machine failure']
    
    # Train/Test Split (Same methodology)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    
    # Load Preprocessor from Step 3
    preprocessor = joblib.load('artifacts/models/preprocessor.pkl')
    
    # Sensible Hyperparameters:
    # n_estimators=100 (standard starting point)
    # max_depth=10 (prevent overfitting to noise)
    # min_samples_split=5 (prevent splitting too fine)
    # min_samples_leaf=2 (prevent tiny leaves)
    # random_state=42 (reproducibility)
    # n_jobs=-1 (use all cores)
    # oob_score=True (to compute out of bag evaluation)
    
    # Model A: Standard Random Forest
    rf_A = RandomForestClassifier(
        n_estimators=100, max_depth=10, min_samples_split=5, 
        min_samples_leaf=2, random_state=42, n_jobs=-1, 
        oob_score=True, class_weight=None
    )
    pipeline_A = Pipeline(steps=[('preprocessor', preprocessor), ('classifier', rf_A)])
    
    # Model B: Class-Weighted Random Forest
    rf_B = RandomForestClassifier(
        n_estimators=100, max_depth=10, min_samples_split=5, 
        min_samples_leaf=2, random_state=42, n_jobs=-1, 
        oob_score=True, class_weight='balanced'
    )
    pipeline_B = Pipeline(steps=[('preprocessor', preprocessor), ('classifier', rf_B)])
    
    # Train
    pipeline_A.fit(X_train, y_train)
    pipeline_B.fit(X_train, y_train)
    
    # Predict
    y_pred_A = pipeline_A.predict(X_test)
    y_proba_A = pipeline_A.predict_proba(X_test)[:, 1]
    
    y_pred_B = pipeline_B.predict(X_test)
    y_proba_B = pipeline_B.predict_proba(X_test)[:, 1]
    
    def evaluate(y_true, y_pred, y_proba):
        return {
            'Precision': float(precision_score(y_true, y_pred)),
            'Recall': float(recall_score(y_true, y_pred)),
            'F1': float(f1_score(y_true, y_pred)),
            'Accuracy': float(accuracy_score(y_true, y_pred)),
            'ROC-AUC': float(roc_auc_score(y_true, y_proba)),
            'PR-AUC': float(average_precision_score(y_true, y_proba))
        }
    
    metrics_A = evaluate(y_test, y_pred_A, y_proba_A)
    metrics_B = evaluate(y_test, y_pred_B, y_proba_B)
    
    # Confusion Matrices
    cm_A = confusion_matrix(y_test, y_pred_A)
    cm_B = confusion_matrix(y_test, y_pred_B)
    
    # Feature Importance (using Model A)
    fitted_preprocessor = pipeline_A.named_steps['preprocessor']
    cat_encoder = fitted_preprocessor.named_transformers_['cat']
    cat_cols = ['Type']
    num_cols = ['Air temperature [K]', 'Process temperature [K]', 'Rotational speed [rpm]', 'Torque [Nm]', 'Tool wear [min]']
    cat_out_cols = cat_encoder.get_feature_names_out(cat_cols)
    feature_names = num_cols + list(cat_out_cols)
    
    importances = pipeline_A.named_steps['classifier'].feature_importances_
    
    # Load LR models for PR curve comparison
    lr_pipeline_A = joblib.load('artifacts/models/lr_model_A.pkl')
    lr_pipeline_B = joblib.load('artifacts/models/lr_model_B.pkl')
    lr_proba_A = lr_pipeline_A.predict_proba(X_test)[:, 1]
    lr_proba_B = lr_pipeline_B.predict_proba(X_test)[:, 1]
    
    # PR Curve Calculation
    pr_dict = {}
    pr_dict['LR Standard'] = precision_recall_curve(y_test, lr_proba_A)
    pr_dict['LR Balanced'] = precision_recall_curve(y_test, lr_proba_B)
    pr_dict['RF Standard'] = precision_recall_curve(y_test, y_proba_A)
    pr_dict['RF Balanced'] = precision_recall_curve(y_test, y_proba_B)
    
    # Visualizations
    
    # 1. & 2. Confusion Matrices
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    sns.heatmap(cm_A, annot=True, fmt='d', cmap='Blues', ax=axes[0],
                xticklabels=['Normal', 'Failure'], yticklabels=['Normal', 'Failure'])
    axes[0].set_title('Standard RF')
    axes[0].set_xlabel('Predicted')
    axes[0].set_ylabel('Actual')
    sns.heatmap(cm_B, annot=True, fmt='d', cmap='Blues', ax=axes[1],
                xticklabels=['Normal', 'Failure'], yticklabels=['Normal', 'Failure'])
    axes[1].set_title('Balanced RF')
    axes[1].set_xlabel('Predicted')
    axes[1].set_ylabel('Actual')
    plt.tight_layout()
    plt.savefig('artifacts/metrics/rf_confusion_matrices.png')
    plt.close()
    
    # 3. Precision-Recall Curve (4 models)
    plt.figure(figsize=(8, 6))
    for name, (prec, rec, _) in pr_dict.items():
        plt.plot(rec, prec, label=name)
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title('Precision-Recall Curve Comparison')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig('artifacts/metrics/pr_curve_comparison.png')
    plt.close()
    
    # 4. Feature Importance
    plt.figure(figsize=(10, 6))
    # sort importances
    indices = np.argsort(importances)[::-1]
    sorted_features = [feature_names[i] for i in indices]
    sorted_importances = importances[indices]
    
    sns.barplot(x=sorted_importances, y=sorted_features)
    plt.title('Random Forest Feature Importance')
    plt.xlabel('Importance')
    plt.tight_layout()
    plt.savefig('artifacts/metrics/rf_feature_importance.png')
    plt.close()
    
    # Save Models
    joblib.dump(pipeline_A, 'artifacts/models/random_forest_standard.joblib')
    joblib.dump(pipeline_B, 'artifacts/models/random_forest_balanced.joblib')
    
    # Save metrics
    metrics = {
        'Standard RF': metrics_A,
        'Balanced RF': metrics_B,
        'Standard RF OOB': float(pipeline_A.named_steps['classifier'].oob_score_),
        'Balanced RF OOB': float(pipeline_B.named_steps['classifier'].oob_score_),
        'Confusion Matrix A': cm_A.tolist(),
        'Confusion Matrix B': cm_B.tolist()
    }
    with open('artifacts/metrics/rf_metrics.json', 'w') as f:
        json.dump(metrics, f, indent=4)
        
    print(json.dumps(metrics, indent=4))
    print("\nFeature Importance:")
    for name, imp in zip(sorted_features, sorted_importances):
        print(f"{name:30}: {imp:.4f}")

if __name__ == '__main__':
    main()

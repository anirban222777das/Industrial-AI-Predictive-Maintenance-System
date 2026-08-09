import pandas as pd
import numpy as np
import joblib
import json
import os
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    precision_score, recall_score, f1_score, accuracy_score,
    roc_auc_score, average_precision_score, confusion_matrix,
    roc_curve, precision_recall_curve
)
from sklearn.model_selection import train_test_split

def main():
    # Load dataset
    df = pd.read_csv('data/raw/ai4i2020.csv')
    drop_cols = ['UDI', 'Product ID', 'TWF', 'HDF', 'PWF', 'OSF', 'RNF', 'Machine failure']
    X = df.drop(columns=drop_cols)
    y = df['Machine failure']
    
    # Train/Test Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    
    # Load Preprocessor from Step 3
    preprocessor = joblib.load('artifacts/models/preprocessor.pkl')
    
    # Create Full Pipelines
    # Model A: Standard Logistic Regression
    pipeline_A = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('classifier', LogisticRegression(class_weight=None, random_state=42, max_iter=1000))
    ])
    
    # Model B: Class-Weighted Logistic Regression
    pipeline_B = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('classifier', LogisticRegression(class_weight='balanced', random_state=42, max_iter=1000))
    ])
    
    # Train Models
    pipeline_A.fit(X_train, y_train)
    pipeline_B.fit(X_train, y_train)
    
    # Generate Predictions (Threshold 0.50)
    y_pred_A = pipeline_A.predict(X_test)
    y_proba_A = pipeline_A.predict_proba(X_test)[:, 1]
    
    y_pred_B = pipeline_B.predict(X_test)
    y_proba_B = pipeline_B.predict_proba(X_test)[:, 1]
    
    # Evaluate Models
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
    
    # Get feature names for coefficients
    fitted_preprocessor = pipeline_A.named_steps['preprocessor']
    cat_encoder = fitted_preprocessor.named_transformers_['cat']
    cat_cols = ['Type']
    num_cols = ['Air temperature [K]', 'Process temperature [K]', 'Rotational speed [rpm]', 'Torque [Nm]', 'Tool wear [min]']
    cat_out_cols = cat_encoder.get_feature_names_out(cat_cols)
    feature_names = num_cols + list(cat_out_cols)
    
    # Coefficients
    coef_A = pipeline_A.named_steps['classifier'].coef_[0]
    coef_B = pipeline_B.named_steps['classifier'].coef_[0]
    
    # Visualizations
    os.makedirs('artifacts/metrics', exist_ok=True)
    
    # 1. Confusion Matrices
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    sns.heatmap(cm_A, annot=True, fmt='d', cmap='Blues', ax=axes[0], 
                xticklabels=['Normal', 'Failure'], yticklabels=['Normal', 'Failure'])
    axes[0].set_title('Model A: Standard LR')
    axes[0].set_xlabel('Predicted')
    axes[0].set_ylabel('Actual')
    
    sns.heatmap(cm_B, annot=True, fmt='d', cmap='Blues', ax=axes[1],
                xticklabels=['Normal', 'Failure'], yticklabels=['Normal', 'Failure'])
    axes[1].set_title('Model B: Balanced LR')
    axes[1].set_xlabel('Predicted')
    axes[1].set_ylabel('Actual')
    plt.tight_layout()
    plt.savefig('artifacts/metrics/confusion_matrices.png')
    plt.close()
    
    # 2. ROC Curve
    fpr_A, tpr_A, _ = roc_curve(y_test, y_proba_A)
    fpr_B, tpr_B, _ = roc_curve(y_test, y_proba_B)
    plt.figure()
    plt.plot(fpr_A, tpr_A, label=f'Model A (AUC = {metrics_A["ROC-AUC"]:.3f})')
    plt.plot(fpr_B, tpr_B, label=f'Model B (AUC = {metrics_B["ROC-AUC"]:.3f})')
    plt.plot([0, 1], [0, 1], 'k--')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curve')
    plt.legend()
    plt.savefig('artifacts/metrics/roc_curve.png')
    plt.close()
    
    # 3. Precision-Recall Curve
    prec_A, rec_A, _ = precision_recall_curve(y_test, y_proba_A)
    prec_B, rec_B, _ = precision_recall_curve(y_test, y_proba_B)
    plt.figure()
    plt.plot(rec_A, prec_A, label=f'Model A (PR-AUC = {metrics_A["PR-AUC"]:.3f})')
    plt.plot(rec_B, prec_B, label=f'Model B (PR-AUC = {metrics_B["PR-AUC"]:.3f})')
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title('Precision-Recall Curve')
    plt.legend()
    plt.savefig('artifacts/metrics/pr_curve.png')
    plt.close()
    
    # 4. Coefficient Plot (using Model B for reference)
    plt.figure(figsize=(10, 6))
    sns.barplot(x=coef_B, y=feature_names)
    plt.title('Logistic Regression Coefficients (Model B: Balanced)')
    plt.xlabel('Coefficient Value')
    plt.tight_layout()
    plt.savefig('artifacts/metrics/lr_coefficients.png')
    plt.close()
    
    # Save Models
    joblib.dump(pipeline_A, 'artifacts/models/lr_model_A.pkl')
    joblib.dump(pipeline_B, 'artifacts/models/lr_model_B.pkl')
    
    # Save Metrics
    metrics = {
        'Model A (Standard)': metrics_A,
        'Model B (Balanced)': metrics_B,
        'Confusion Matrix A': cm_A.tolist(),
        'Confusion Matrix B': cm_B.tolist()
    }
    with open('artifacts/metrics/lr_metrics.json', 'w') as f:
        json.dump(metrics, f, indent=4)
        
    # Output to console
    print(json.dumps(metrics, indent=4))
    print("\nFeature Coefficients (Model B):")
    for name, coef in zip(feature_names, coef_B):
        print(f"{name:30}: {coef:.4f}")
    
if __name__ == '__main__':
    main()

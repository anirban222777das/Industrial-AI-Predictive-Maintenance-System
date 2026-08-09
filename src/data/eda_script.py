import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

def run_eda():
    data_path = 'data/raw/ai4i2020.csv'
    df = pd.read_csv(data_path)
    
    print("--- 1. SHAPE ---")
    print(df.shape)
    
    print("\n--- 2. COLUMNS ---")
    print(df.columns.tolist())
    
    print("\n--- 3. DATA TYPES ---")
    print(df.dtypes)
    
    print("\n--- 4. MISSING VALUES ---")
    print(df.isnull().sum())
    
    print("\n--- 5. DUPLICATE ROWS ---")
    print(df.duplicated().sum())
    
    print("\n--- 6. UNIQUE VALUES (Categorical) ---")
    categorical_cols = df.select_dtypes(include=['object']).columns
    for col in categorical_cols:
        print(f"{col}: {df[col].nunique()} unique values -> {df[col].unique()[:10]}")
        
    print("\n--- 7. DESCRIPTIVE STATISTICS ---")
    print(df.describe())
    
    print("\n--- 8. TARGET DISTRIBUTION ---")
    if 'Machine failure' in df.columns:
        print(df['Machine failure'].value_counts(normalize=True))
        print(df['Machine failure'].value_counts())
    
    # Save plots
    os.makedirs('artifacts/metrics', exist_ok=True)
    
    # Target imbalance plot
    plt.figure(figsize=(6,4))
    sns.countplot(data=df, x='Machine failure')
    plt.title('Target Imbalance: Machine Failure')
    plt.savefig('artifacts/metrics/target_imbalance.png')
    plt.close()
    
    # Numerical distributions
    num_cols = df.select_dtypes(include=[np.number]).columns.drop(['UDI', 'Machine failure'], errors='ignore')
    # exclude failure modes from general numerical distributions as they are boolean
    failure_modes = ['TWF', 'HDF', 'PWF', 'OSF', 'RNF']
    num_cols = [c for c in num_cols if c not in failure_modes]
    
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes = axes.flatten()
    for i, col in enumerate(num_cols):
        if i < len(axes):
            sns.histplot(data=df, x=col, kde=True, ax=axes[i], bins=30)
            axes[i].set_title(f'Distribution of {col}')
    plt.tight_layout()
    plt.savefig('artifacts/metrics/numerical_distributions.png')
    plt.close()
    
    # Correlation Matrix
    plt.figure(figsize=(10, 8))
    # Correlation only for numerical columns
    corr_cols = df.select_dtypes(include=[np.number]).columns.drop('UDI', errors='ignore')
    corr = df[corr_cols].corr()
    sns.heatmap(corr, annot=True, cmap='coolwarm', fmt=".2f")
    plt.title('Correlation Matrix')
    plt.savefig('artifacts/metrics/correlation_matrix.png')
    plt.close()

    # Machine failure by failure type
    plt.figure(figsize=(8,5))
    failure_counts = df[failure_modes].sum()
    sns.barplot(x=failure_counts.index, y=failure_counts.values)
    plt.title('Machine Failures by Type')
    plt.ylabel('Count')
    plt.savefig('artifacts/metrics/failure_by_type.png')
    plt.close()

if __name__ == '__main__':
    run_eda()

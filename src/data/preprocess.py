import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
import joblib
import os

def main():
    # 1. Load dataset
    print("--- 1. Load the dataset ---")
    df = pd.read_csv('data/raw/ai4i2020.csv')
    expected_cols = [
        'UDI', 'Product ID', 'Type', 'Air temperature [K]', 
        'Process temperature [K]', 'Rotational speed [rpm]', 
        'Torque [Nm]', 'Tool wear [min]', 'Machine failure', 
        'TWF', 'HDF', 'PWF', 'OSF', 'RNF'
    ]
    if list(df.columns) != expected_cols:
        print(f"WARNING: Columns differ!\nExpected: {expected_cols}\nFound: {list(df.columns)}")
        return
    else:
        print("Columns match expected names.")

    # 2. Separate X and y
    print("\n--- 2. Separate X and y ---")
    drop_cols = ['UDI', 'Product ID', 'TWF', 'HDF', 'PWF', 'OSF', 'RNF', 'Machine failure']
    X = df.drop(columns=drop_cols)
    y = df['Machine failure']
    print(f"X shape: {X.shape}")
    print(f"y shape: {y.shape}")
    print(f"X columns: {X.columns.tolist()}")
    print(f"Target distribution:\n{y.value_counts(normalize=True)}")

    # 3. Train/test split
    print("\n--- 3. Train/test split ---")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    print("Training set class distribution:")
    print(y_train.value_counts(normalize=True))
    print("Testing set class distribution:")
    print(y_test.value_counts(normalize=True))

    # 4. Identify feature types
    print("\n--- 4. Identify feature types ---")
    cat_cols = ['Type']
    num_cols = [
        'Air temperature [K]', 'Process temperature [K]', 
        'Rotational speed [rpm]', 'Torque [Nm]', 'Tool wear [min]'
    ]
    print(f"Categorical features: {cat_cols}")
    print(f"Numerical features: {num_cols}")

    # 5. Build scikit-learn preprocessing pipeline
    print("\n--- 5 & 6. Build and Fit Preprocessing Pipeline ---")
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), num_cols),
            ('cat', OneHotEncoder(sparse_output=False), cat_cols)
        ]
    )

    # Fit ONLY on training data
    X_train_transformed = preprocessor.fit_transform(X_train)
    # Transform test data
    X_test_transformed = preprocessor.transform(X_test)

    # 7. Check the transformed data
    print("\n--- 7. Check transformed data ---")
    print(f"X_train_transformed shape: {X_train_transformed.shape}")
    print(f"X_test_transformed shape: {X_test_transformed.shape}")
    print(f"NaNs in train: {np.isnan(X_train_transformed).sum()}")
    print(f"NaNs in test: {np.isnan(X_test_transformed).sum()}")
    print(f"Infs in train: {np.isinf(X_train_transformed).sum()}")
    
    cat_encoder = preprocessor.named_transformers_['cat']
    cat_out_cols = cat_encoder.get_feature_names_out(cat_cols)
    all_out_cols = num_cols + list(cat_out_cols)
    print(f"Transformed feature names: {all_out_cols}")

    # 8. Important leakage check
    print("\n--- 8. Leakage check ---")
    leakage_found = [col for col in drop_cols if col in all_out_cols]
    if len(leakage_found) == 0:
        print("SUCCESS: No leakage columns found in the final feature matrix.")
    else:
        print(f"FAILURE: Leakage columns found: {leakage_found}")

    # Save to disk for ML modeling
    os.makedirs('data/processed', exist_ok=True)
    os.makedirs('artifacts/models', exist_ok=True)
    np.save('data/processed/X_train.npy', X_train_transformed)
    np.save('data/processed/X_test.npy', X_test_transformed)
    np.save('data/processed/y_train.npy', y_train.values)
    np.save('data/processed/y_test.npy', y_test.values)
    joblib.dump(preprocessor, 'artifacts/models/preprocessor.pkl')
    
    # Save feature names for explainability (SHAP)
    with open('data/processed/feature_names.txt', 'w') as f:
        for name in all_out_cols:
            f.write(name + "\n")
            
    print("\nPreprocessing complete. Data saved to data/processed/")

if __name__ == '__main__':
    main()

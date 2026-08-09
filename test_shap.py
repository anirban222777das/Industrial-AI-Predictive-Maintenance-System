import joblib
import shap

ml_pipeline = joblib.load('artifacts/models/locked_xgboost_pipeline.joblib')
calibrator = ml_pipeline.named_steps['classifier']
base_xgb = calibrator.calibrated_classifiers_[0].estimator

print("XGBoost type:", type(base_xgb))
try:
    explainer = shap.TreeExplainer(base_xgb)
    print("TreeExplainer initialized successfully!")
except Exception as e:
    print("TreeExplainer failed:", str(e))

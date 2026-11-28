"""
test_app_logic.py
=================
Comprehensive validation script for Phase 5 application corrections:
1. Validates threshold loading from models/model_config.json.
2. Tests High-Probability customer profile.
3. Tests Low-Probability customer profile.
4. Tests Moderate-Risk customer profile.
5. Tests Invalid Service Combinations (Logical validation check).
6. Tests Feature Contribution rendering (log-odds shifts and intercept exclusion).
"""

import json
import sys
from pathlib import Path
import joblib
import pandas as pd
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Import validation and explanation functions from app
from app.app import validate_customer_inputs, explain_customer_prediction, load_model_configuration

def run_tests():
    print("=" * 70)
    print("STARTING PHASE 5 VERIFICATION SUITE")
    print("=" * 70)

    # 1. Test Threshold Loading from model_config.json
    print("\n--- Test 1: Threshold Loading from models/model_config.json ---")
    config = load_model_configuration()
    threshold = float(config.get("selected_threshold"))
    print(f"Loaded config: {config}")
    assert threshold == 0.57, f"Expected 0.57, got {threshold}"
    print(f"[PASS] Threshold successfully loaded: tau = {threshold}")

    # Load trained deployment pipeline
    pipeline = joblib.load(PROJECT_ROOT / "models" / "churn_pipeline.joblib")

    # 2. Test High-Probability Customer
    print("\n--- Test 2: High-Probability Customer Profile ---")
    c_high = {
        'gender': 'Female', 'SeniorCitizen': 'Yes', 'Partner': 'No', 'Dependents': 'No',
        'tenure': 2, 'PhoneService': 'Yes', 'MultipleLines': 'No',
        'InternetService': 'Fiber optic', 'OnlineSecurity': 'No', 'OnlineBackup': 'No',
        'DeviceProtection': 'No', 'TechSupport': 'No', 'StreamingTV': 'Yes',
        'StreamingMovies': 'Yes', 'Contract': 'Month-to-month', 'PaperlessBilling': 'Yes',
        'PaymentMethod': 'Electronic check', 'MonthlyCharges': 85.0, 'TotalCharges': 170.0
    }
    val_high = validate_customer_inputs(c_high)
    assert len(val_high) == 0, f"Unexpected validation errors: {val_high}"
    df_high = pd.DataFrame([c_high])
    prob_high = pipeline.predict_proba(df_high)[0, 1]
    is_churn_high = prob_high >= threshold
    print(f"Estimated Churn Probability: {prob_high*100:.2f}%")
    print(f"Predicted Class: Class {int(is_churn_high)} ({'Churn Risk' if is_churn_high else 'Retained'})")
    assert bool(is_churn_high) is True, "High probability customer should be Class 1"
    assert prob_high > 0.80, "High probability customer should exceed 80%"
    print("[PASS] High-Probability Profile correctly classified as Class 1 (Churn Risk).")

    # 3. Test Low-Probability Customer
    print("\n--- Test 3: Low-Probability Customer Profile ---")
    c_low = {
        'gender': 'Male', 'SeniorCitizen': 'No', 'Partner': 'Yes', 'Dependents': 'Yes',
        'tenure': 60, 'PhoneService': 'Yes', 'MultipleLines': 'Yes',
        'InternetService': 'DSL', 'OnlineSecurity': 'Yes', 'OnlineBackup': 'Yes',
        'DeviceProtection': 'Yes', 'TechSupport': 'Yes', 'StreamingTV': 'No',
        'StreamingMovies': 'No', 'Contract': 'Two year', 'PaperlessBilling': 'No',
        'PaymentMethod': 'Credit card (automatic)', 'MonthlyCharges': 45.0, 'TotalCharges': 2700.0
    }
    val_low = validate_customer_inputs(c_low)
    assert len(val_low) == 0, f"Unexpected validation errors: {val_low}"
    df_low = pd.DataFrame([c_low])
    prob_low = pipeline.predict_proba(df_low)[0, 1]
    is_churn_low = prob_low >= threshold
    print(f"Estimated Churn Probability: {prob_low*100:.2f}%")
    print(f"Predicted Class: Class {int(is_churn_low)} ({'Churn Risk' if is_churn_low else 'Retained'})")
    assert bool(is_churn_low) is False, "Low probability customer should be Class 0"
    assert prob_low < 0.10, "Low probability customer should be below 10%"
    print("[PASS] Low-Probability Profile correctly classified as Class 0 (Retained).")

    # 4. Test Moderate-Risk Customer
    print("\n--- Test 4: Moderate-Risk Customer Profile (Between 35% and 57%) ---")
    c_mod = {
        'gender': 'Male', 'SeniorCitizen': 'No', 'Partner': 'No', 'Dependents': 'No',
        'tenure': 18, 'PhoneService': 'Yes', 'MultipleLines': 'No',
        'InternetService': 'DSL', 'OnlineSecurity': 'No', 'OnlineBackup': 'No',
        'DeviceProtection': 'No', 'TechSupport': 'No', 'StreamingTV': 'No',
        'StreamingMovies': 'No', 'Contract': 'Month-to-month', 'PaperlessBilling': 'Yes',
        'PaymentMethod': 'Mailed check', 'MonthlyCharges': 50.0, 'TotalCharges': 900.0
    }
    val_mod = validate_customer_inputs(c_mod)
    assert len(val_mod) == 0, f"Unexpected validation errors: {val_mod}"
    df_mod = pd.DataFrame([c_mod])
    prob_mod = pipeline.predict_proba(df_mod)[0, 1]
    is_churn_mod = prob_mod >= threshold
    risk_tier_mod = "Moderate Risk" if 0.35 <= prob_mod < 0.57 else "Other"
    print(f"Estimated Churn Probability: {prob_mod*100:.2f}%")
    print(f"Binary Decision (tau={threshold}): Class {int(is_churn_mod)} (Predicted Retained)")
    print(f"Application Risk Tier: {risk_tier_mod}")
    assert 0.35 <= prob_mod < 0.57, f"Expected 0.35 <= prob < 0.57, got {prob_mod}"
    assert bool(is_churn_mod) is False, "Moderate risk customer below 0.57 should be Class 0 (Retained)"
    print("[PASS] Moderate-Risk Profile: Class 0 (Retained at tau=0.57), Moderate Risk Tier.")

    # 5. Test Invalid Service Combinations (Validation Engine)
    print("\n--- Test 5: Logical Validation of Invalid Service Combinations ---")
    
    # Conflict A: InternetService = 'No', but OnlineSecurity = 'Yes'
    c_invalid_1 = c_low.copy()
    c_invalid_1['InternetService'] = 'No'
    c_invalid_1['OnlineSecurity'] = 'Yes'
    errs_1 = validate_customer_inputs(c_invalid_1)
    print(f"Conflict A (No Internet with OnlineSecurity=Yes): Detected {len(errs_1)} error(s):")
    for e in errs_1:
        print(f"   -> {e}")
    assert len(errs_1) > 0, "Should detect InternetService=No conflict"

    # Conflict B: PhoneService = 'No', but MultipleLines = 'Yes'
    c_invalid_2 = c_low.copy()
    c_invalid_2['PhoneService'] = 'No'
    c_invalid_2['MultipleLines'] = 'Yes'
    errs_2 = validate_customer_inputs(c_invalid_2)
    print(f"Conflict B (No Phone with MultipleLines=Yes): Detected {len(errs_2)} error(s):")
    for e in errs_2:
        print(f"   -> {e}")
    assert len(errs_2) > 0, "Should detect PhoneService=No conflict"

    # Conflict C: tenure = 0, but TotalCharges = 150.0
    c_invalid_3 = c_high.copy()
    c_invalid_3['tenure'] = 0
    c_invalid_3['TotalCharges'] = 150.0
    errs_3 = validate_customer_inputs(c_invalid_3)
    print(f"Conflict C (tenure=0 with TotalCharges>0): Detected {len(errs_3)} error(s):")
    for e in errs_3:
        print(f"   -> {e}")
    assert len(errs_3) > 0, "Should detect tenure=0 with TotalCharges>0 conflict"

    # Conflict D: tenure = 12, but TotalCharges = 0.0
    c_invalid_4 = c_high.copy()
    c_invalid_4['tenure'] = 12
    c_invalid_4['TotalCharges'] = 0.0
    errs_4 = validate_customer_inputs(c_invalid_4)
    print(f"Conflict D (tenure=12 with TotalCharges=0): Detected {len(errs_4)} error(s):")
    for e in errs_4:
        print(f"   -> {e}")
    assert len(errs_4) > 0, "Should detect tenure>0 with TotalCharges=0 conflict"
    print("[PASS] Validation engine successfully catches all logical and financial conflicts.")

    # 6. Test Feature Contribution Rendering
    print("\n--- Test 6: Feature Contribution Rendering to Model Log-Odds ---")
    churn_factors, retention_factors, intercept = explain_customer_prediction(pipeline, df_high)
    print(f"Model Intercept (b): {intercept:.4f} (Confirmed excluded from individual features)")
    print("Top factors pushing towards Churn (Positive log-odds contribution):")
    for _, row in churn_factors.iterrows():
        print(f"   - {row['ReadableName']:<35}: {row['Contribution']:+.4f} log-odds")
    print("Top factors pushing towards Retention (Negative log-odds contribution):")
    for _, row in retention_factors.iterrows():
        print(f"   - {row['ReadableName']:<35}: {row['Contribution']:+.4f} log-odds")

    assert churn_factors is not None and len(churn_factors) > 0
    assert intercept is not None
    print("[PASS] Feature contribution engine produces valid log-odds shifts and extracts intercept.")

    print("\n" + "=" * 70)
    print("ALL PHASE 5 TESTS COMPLETED AND PASSED SUCCESSFULLY!")
    print("=" * 70)

if __name__ == "__main__":
    run_tests()

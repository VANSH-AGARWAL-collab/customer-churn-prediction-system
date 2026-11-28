"""
analytics_engine.py
===================
Core ML inference, validation, log-odds explanation, counterfactual optimization,
historical cohort twin matching, batch CSV scoring, and business ROI simulation.
"""

from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "Telco-Customer-Churn.csv"
X_TEST_RAW_PATH = PROJECT_ROOT / "data" / "processed" / "X_test_raw.csv"
Y_TEST_PATH = PROJECT_ROOT / "data" / "processed" / "y_test.csv"

FEATURE_COLUMNS = [
    "gender", "SeniorCitizen", "Partner", "Dependents", "tenure",
    "PhoneService", "MultipleLines", "InternetService",
    "OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport",
    "StreamingTV", "StreamingMovies", "Contract", "PaperlessBilling",
    "PaymentMethod", "MonthlyCharges", "TotalCharges"
]

INTERNET_ADDON_COLS = [
    "OnlineSecurity", "OnlineBackup", "DeviceProtection",
    "TechSupport", "StreamingTV", "StreamingMovies"
]

PRESETS: Dict[str, Dict] = {
    "⚠️ High-Probability Profile (Fiber Optic, Month-to-Month, Low Tenure)": {
        "gender": "Female", "SeniorCitizen": "Yes", "Partner": "No", "Dependents": "No",
        "tenure": 2, "PhoneService": "Yes", "MultipleLines": "No", "InternetService": "Fiber optic",
        "OnlineSecurity": "No", "OnlineBackup": "No", "DeviceProtection": "No", "TechSupport": "No",
        "StreamingTV": "Yes", "StreamingMovies": "Yes", "Contract": "Month-to-month",
        "PaperlessBilling": "Yes", "PaymentMethod": "Electronic check",
        "MonthlyCharges": 85.0, "TotalCharges": 170.0
    },
    "⚖️ Moderate-Risk Profile (DSL, Month-to-Month, Tenure: 18 mo, Mailed Check)": {
        "gender": "Male", "SeniorCitizen": "No", "Partner": "No", "Dependents": "No",
        "tenure": 18, "PhoneService": "Yes", "MultipleLines": "No", "InternetService": "DSL",
        "OnlineSecurity": "No", "OnlineBackup": "No", "DeviceProtection": "No", "TechSupport": "No",
        "StreamingTV": "No", "StreamingMovies": "No", "Contract": "Month-to-month",
        "PaperlessBilling": "Yes", "PaymentMethod": "Mailed check",
        "MonthlyCharges": 50.0, "TotalCharges": 900.0
    },
    "✅ Low-Probability Profile (2-Year Contract, Automatic Pay, High Tenure)": {
        "gender": "Male", "SeniorCitizen": "No", "Partner": "Yes", "Dependents": "Yes",
        "tenure": 60, "PhoneService": "Yes", "MultipleLines": "Yes", "InternetService": "DSL",
        "OnlineSecurity": "Yes", "OnlineBackup": "Yes", "DeviceProtection": "Yes", "TechSupport": "Yes",
        "StreamingTV": "No", "StreamingMovies": "No", "Contract": "Two year",
        "PaperlessBilling": "No", "PaymentMethod": "Credit card (automatic)",
        "MonthlyCharges": 45.0, "TotalCharges": 2700.0
    },
    "Custom Customer Input": {
        "gender": "Male", "SeniorCitizen": "No", "Partner": "No", "Dependents": "No",
        "tenure": 12, "PhoneService": "Yes", "MultipleLines": "No", "InternetService": "DSL",
        "OnlineSecurity": "No", "OnlineBackup": "No", "DeviceProtection": "No", "TechSupport": "No",
        "StreamingTV": "No", "StreamingMovies": "No", "Contract": "Month-to-month",
        "PaperlessBilling": "Yes", "PaymentMethod": "Electronic check",
        "MonthlyCharges": 55.0, "TotalCharges": 660.0
    },
}


def validate_customer_inputs(inputs: Dict) -> List[str]:
    """
    Validates logical consistency and domain rules of customer inputs.
    Returns a list of human-readable error messages if violations occur.
    """
    errors: List[str] = []

    internet_addons = [
        ("OnlineSecurity", inputs.get("OnlineSecurity")),
        ("OnlineBackup", inputs.get("OnlineBackup")),
        ("DeviceProtection", inputs.get("DeviceProtection")),
        ("TechSupport", inputs.get("TechSupport")),
        ("StreamingTV", inputs.get("StreamingTV")),
        ("StreamingMovies", inputs.get("StreamingMovies")),
    ]

    if inputs.get("InternetService") == "No":
        for addon_name, addon_val in internet_addons:
            if addon_val != "No internet service":
                errors.append(
                    f"Logical Conflict: When Internet Service is 'No', '{addon_name}' must be set to "
                    f"'No internet service' (currently '{addon_val}')."
                )
    else:
        for addon_name, addon_val in internet_addons:
            if addon_val == "No internet service":
                errors.append(
                    f"Logical Conflict: When Internet Service is '{inputs.get('InternetService')}', "
                    f"'{addon_name}' cannot be 'No internet service'. Please select 'Yes' or 'No'."
                )

    if inputs.get("PhoneService") == "No":
        if inputs.get("MultipleLines") != "No phone service":
            errors.append(
                f"Logical Conflict: When Phone Service is 'No', 'Multiple Lines' must be 'No phone service' "
                f"(currently '{inputs.get('MultipleLines')}')."
            )
    else:
        if inputs.get("MultipleLines") == "No phone service":
            errors.append(
                "Logical Conflict: When Phone Service is 'Yes', 'Multiple Lines' cannot be 'No phone service'. "
                "Please select 'Yes' or 'No'."
            )

    tenure_val = inputs.get("tenure", 0)
    total_val = inputs.get("TotalCharges", 0.0)
    monthly_val = inputs.get("MonthlyCharges", 0.0)

    if tenure_val == 0:
        if total_val != 0.0:
            errors.append(
                f"Logical Conflict: For brand-new customers with tenure = 0 months, Total Charges must be 0.0 "
                f"(currently ${total_val:.2f})."
            )
    else:
        if total_val <= 0.0:
            errors.append(
                f"Financial Input Error: For customers with tenure = {tenure_val} month(s), "
                f"Total Charges must be greater than $0.00."
            )

    if monthly_val < 0.0:
        errors.append("Financial Input Error: Monthly Charges cannot be negative.")

    return errors


def classify_risk_tier(prob: float, threshold: float = 0.57) -> Tuple[str, str, str]:
    """Returns (risk_tier, badge_css_class, description)."""
    if prob >= threshold:
        return (
            "High Risk",
            "tier-badge-high",
            "Profile exhibits elevated statistical association with churn cohorts.",
        )
    if prob >= 0.35:
        return (
            "Moderate Risk",
            "tier-badge-moderate",
            "Profile displays intermediate statistical association with churn cohorts.",
        )
    return (
        "Low Risk",
        "tier-badge-low",
        "Profile displays strong statistical association with retained customer cohorts.",
    )


def format_feature_name(name: str) -> str:
    """Formats ColumnTransformer output feature names into readable labels."""
    return name.replace("cat__", "").replace("num__", "").replace("_", ": ")


def explain_customer_prediction(pipeline, input_df: pd.DataFrame):
    """
    Computes linear contributions (w_i * x_i) to model log-odds.
    Returns (churn_drivers, retention_drivers, intercept).
    """
    try:
        preprocessor = pipeline.named_steps["preprocessor"]
        classifier = pipeline.named_steps["classifier"]

        X_trans = preprocessor.transform(input_df)
        coefs = classifier.coef_[0]
        intercept = float(classifier.intercept_[0])

        contributions = X_trans.iloc[0].values * coefs
        contrib_df = pd.DataFrame({
            "Feature": X_trans.columns,
            "Contribution": contributions,
        }).sort_values(by="Contribution", ascending=False)
        contrib_df["ReadableName"] = contrib_df["Feature"].apply(format_feature_name)

        churn_drivers = contrib_df[contrib_df["Contribution"] > 0.05].head(4)
        retention_drivers = contrib_df[contrib_df["Contribution"] < -0.05].tail(4).iloc[::-1]

        return churn_drivers, retention_drivers, intercept
    except Exception:
        return None, None, None


def compute_full_prediction_breakdown(pipeline, input_df: pd.DataFrame) -> Dict:
    """
    Computes exact probability, log-odds z, intercept, and full feature contribution table
    for waterfall visualizations and sigmoid curve plotting.
    """
    preprocessor = pipeline.named_steps["preprocessor"]
    classifier = pipeline.named_steps["classifier"]

    X_trans = preprocessor.transform(input_df)
    x_vec = X_trans.iloc[0].values
    coefs = classifier.coef_[0]
    intercept = float(classifier.intercept_[0])
    contributions = x_vec * coefs

    log_odds_z = float(intercept + np.sum(contributions))
    prob = float(pipeline.predict_proba(input_df)[0, 1])

    df_all = pd.DataFrame({
        "Feature": X_trans.columns,
        "ReadableName": [format_feature_name(c) for c in X_trans.columns],
        "TransformedValue": x_vec,
        "Weight": coefs,
        "Contribution": contributions,
    })
    # Keep features that actually contribute (non-zero transformed value or numerical)
    active_df = df_all[np.abs(df_all["Contribution"]) > 1e-6].copy()
    active_df["AbsContribution"] = active_df["Contribution"].abs()
    active_df = active_df.sort_values("AbsContribution", ascending=False)

    return {
        "prob": prob,
        "log_odds_z": log_odds_z,
        "intercept": intercept,
        "all_contributions": df_all,
        "active_contributions": active_df,
    }


def find_counterfactual_paths(
    pipeline,
    customer_dict: Dict,
    threshold: float = 0.57,
    target_low_risk: float = 0.35,
) -> pd.DataFrame:
    """
    Computes minimal actionable changes (single interventions and 2-action bundles)
    to reduce churn probability below threshold and/or into the Low Risk tier.
    """
    base_prob = float(pipeline.predict_proba(pd.DataFrame([customer_dict]))[0, 1])
    candidates: List[Tuple[str, int, Dict]] = []

    def _add_candidate(label: str, effort: int, updates: Dict):
        mod = customer_dict.copy()
        mod.update(updates)
        if not validate_customer_inputs(mod):
            candidates.append((label, effort, mod))

    # Single actionable interventions
    if customer_dict["Contract"] != "One year":
        _add_candidate("Upgrade Contract -> One year", 1, {"Contract": "One year"})
    if customer_dict["Contract"] != "Two year":
        _add_candidate("Upgrade Contract -> Two year", 2, {"Contract": "Two year"})

    if customer_dict["PaymentMethod"] in ("Electronic check", "Mailed check"):
        _add_candidate(
            "Switch Payment -> Credit card (automatic)",
            1,
            {"PaymentMethod": "Credit card (automatic)"},
        )
        _add_candidate(
            "Switch Payment -> Bank transfer (automatic)",
            1,
            {"PaymentMethod": "Bank transfer (automatic)"},
        )

    if customer_dict["InternetService"] != "No":
        if customer_dict["OnlineSecurity"] == "No":
            _add_candidate("Enable Online Security", 1, {"OnlineSecurity": "Yes"})
        if customer_dict["TechSupport"] == "No":
            _add_candidate("Enable Tech Support", 1, {"TechSupport": "Yes"})
        if customer_dict["OnlineBackup"] == "No":
            _add_candidate("Enable Online Backup", 1, {"OnlineBackup": "Yes"})

    if customer_dict["PaperlessBilling"] == "Yes":
        _add_candidate("Switch to Paper Billing", 1, {"PaperlessBilling": "No"})

    if customer_dict["MonthlyCharges"] > 35.0:
        discounted = max(18.0, round(customer_dict["MonthlyCharges"] - 15.0, 2))
        _add_candidate(
            f"Apply -$15/mo Retention Discount (${discounted:.2f}/mo)",
            2,
            {"MonthlyCharges": discounted},
        )

    # 2-Action high-leverage retention bundles
    if customer_dict["Contract"] == "Month-to-month":
        if customer_dict["PaymentMethod"] in ("Electronic check", "Mailed check"):
            _add_candidate(
                "One-year Contract + Auto-Pay (Credit Card)",
                2,
                {"Contract": "One year", "PaymentMethod": "Credit card (automatic)"},
            )
            _add_candidate(
                "Two-year Contract + Auto-Pay (Credit Card)",
                3,
                {"Contract": "Two year", "PaymentMethod": "Credit card (automatic)"},
            )
        if customer_dict["InternetService"] != "No" and (
            customer_dict["OnlineSecurity"] == "No" or customer_dict["TechSupport"] == "No"
        ):
            _add_candidate(
                "One-year Contract + Online Security & Tech Support",
                3,
                {"Contract": "One year", "OnlineSecurity": "Yes", "TechSupport": "Yes"},
            )
            _add_candidate(
                "Two-year Contract + Online Security & Tech Support + Auto-Pay",
                4,
                {
                    "Contract": "Two year",
                    "OnlineSecurity": "Yes",
                    "TechSupport": "Yes",
                    "PaymentMethod": "Credit card (automatic)",
                },
            )

    if not candidates:
        return pd.DataFrame()

    cand_df = pd.DataFrame([c[2] for c in candidates])
    probs = pipeline.predict_proba(cand_df)[:, 1]

    rows = []
    for (label, effort, _), new_prob in zip(candidates, probs):
        delta = float(new_prob - base_prob)
        if delta >= -0.005:
            continue
        if new_prob < target_low_risk:
            outcome = "Low Risk Tier (Class 0)"
        elif new_prob < threshold:
            outcome = "Retained (Class 0)"
        else:
            outcome = "Reduced Risk (Still Class 1)"
        rows.append({
            "Action Plan": label,
            "Effort": effort,
            "New Probability": float(new_prob),
            "Delta Prob": delta,
            "Flips to Retained": bool(new_prob < threshold),
            "Outcome": outcome,
        })

    if not rows:
        return pd.DataFrame()

    res_df = pd.DataFrame(rows).sort_values(
        by=["Flips to Retained", "Effort", "New Probability"],
        ascending=[False, True, True],
    )
    return res_df.reset_index(drop=True)


def clean_telco_dataframe(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Cleans a raw Telco dataframe cleanly without mutating the source."""
    df = raw_df.copy()
    if "TotalCharges" in df.columns:
        blank_mask = df["TotalCharges"].astype(str).str.strip() == ""
        if blank_mask.any():
            df.loc[blank_mask, "TotalCharges"] = "0.0"
        df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0.0)
    if "SeniorCitizen" in df.columns and pd.api.types.is_numeric_dtype(df["SeniorCitizen"]):
        df["SeniorCitizen"] = df["SeniorCitizen"].map({0: "No", 1: "Yes"}).fillna("No")
    return df


def find_historical_twins(
    pipeline,
    raw_df: pd.DataFrame,
    X_raw_transformed: np.ndarray,
    customer_dict: Dict,
    k: int = 5,
) -> Tuple[pd.DataFrame, Dict]:
    """
    Finds the top-k nearest historical customers in standardized preprocessor feature space.
    Returns (twins_df, summary_dict).
    """
    preprocessor = pipeline.named_steps["preprocessor"]
    query_vec = preprocessor.transform(pd.DataFrame([customer_dict])).values[0]

    dists = np.linalg.norm(X_raw_transformed - query_vec, axis=1)
    top_idx = np.argsort(dists)[:k]

    twins = raw_df.iloc[top_idx].copy()
    top_dists = dists[top_idx]
    # Convert Euclidean distance in standardized+onehot space to intuitive 0-100% similarity
    similarity = 100.0 / (1.0 + top_dists)
    twins.insert(0, "Similarity %", np.round(similarity, 1))

    cols_to_show = [
        c for c in [
            "Similarity %", "Churn", "tenure", "Contract",
            "InternetService", "MonthlyCharges", "PaymentMethod", "TotalCharges"
        ] if c in twins.columns
    ]
    twins_view = twins[cols_to_show].reset_index(drop=True)

    churn_count = int((twins["Churn"] == "Yes").sum()) if "Churn" in twins.columns else 0
    summary = {
        "total": len(twins),
        "churned_count": churn_count,
        "retained_count": len(twins) - churn_count,
        "churn_rate": churn_count / max(len(twins), 1),
    }
    return twins_view, summary


def score_batch_dataframe(
    pipeline,
    uploaded_df: pd.DataFrame,
    threshold: float = 0.57,
) -> Tuple[pd.DataFrame, Dict]:
    """
    Validates and scores a batch DataFrame of customers.
    Accepts either 19-feature CSVs or full raw Telco CSVs (with customerID / Churn).
    """
    cleaned = clean_telco_dataframe(uploaded_df)
    if cleaned.empty:
        raise ValueError("Uploaded CSV contains 0 customer rows.")
    missing = [col for col in FEATURE_COLUMNS if col not in cleaned.columns]
    if missing:
        raise ValueError(f"Uploaded CSV is missing required feature columns: {missing}")

    X_batch = cleaned[FEATURE_COLUMNS].copy()
    for num_col in ("tenure", "MonthlyCharges", "TotalCharges"):
        X_batch[num_col] = pd.to_numeric(X_batch[num_col], errors="coerce")
        if X_batch[num_col].isna().any():
            raise ValueError(f"Column '{num_col}' contains missing or non-numeric values.")
    probs = pipeline.predict_proba(X_batch)[:, 1]
    preds = (probs >= threshold).astype(int)

    tiers = [classify_risk_tier(float(p), threshold)[0] for p in probs]

    # Row-level logical validation check
    invalid_rows = 0
    validation_flags = []
    for record in X_batch.to_dict(orient="records"):
        errs = validate_customer_inputs(record)
        if errs:
            invalid_rows += 1
            validation_flags.append(f"⚠️ {len(errs)} conflict(s)")
        else:
            validation_flags.append("Valid")

    scored = cleaned.copy()
    scored["Churn_Probability_%"] = np.round(probs * 100.0, 2)
    scored["Predicted_Class"] = np.where(preds == 1, "Class 1 (Churn Risk)", "Class 0 (Retained)")
    scored["Risk_Tier"] = tiers
    scored["Validation_Status"] = validation_flags

    high_mask = preds == 1
    monthly_rev_at_risk = float(scored.loc[high_mask, "MonthlyCharges"].sum()) if "MonthlyCharges" in scored.columns else 0.0
    total_monthly_rev = float(scored["MonthlyCharges"].sum()) if "MonthlyCharges" in scored.columns else 0.0

    summary = {
        "total_customers": len(scored),
        "high_risk_count": int((scored["Risk_Tier"] == "High Risk").sum()),
        "moderate_risk_count": int((scored["Risk_Tier"] == "Moderate Risk").sum()),
        "low_risk_count": int((scored["Risk_Tier"] == "Low Risk").sum()),
        "predicted_churn_rate": float(preds.mean()) if len(preds) else 0.0,
        "monthly_rev_at_risk": monthly_rev_at_risk,
        "total_monthly_rev": total_monthly_rev,
        "invalid_rows": invalid_rows,
    }
    return scored, summary


def compute_threshold_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float) -> Dict:
    """Computes live classification metrics and confusion matrix at any threshold."""
    y_pred = (y_prob >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()
    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "pr_auc": float(average_precision_score(y_true, y_prob)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def compute_roi_curve(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    ltv: float = 1200.0,
    offer_cost: float = 45.0,
    acceptance_rate: float = 0.40,
) -> pd.DataFrame:
    """
    Simulates expected net retention savings across decision thresholds [0.10, 0.90]
    on the held-out test cohort (1,409 customers).
    """
    thresholds = np.round(np.linspace(0.10, 0.90, 81), 2)
    rows = []
    for tau in thresholds:
        y_pred = (y_prob >= tau).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
        # Only targeted customers (TP + FP) receive the retention offer
        targeted = int(tp + fp)
        saved_churners = tp * acceptance_rate
        gross_saved_value = saved_churners * ltv
        intervention_spend = targeted * offer_cost
        net_savings = gross_saved_value - intervention_spend
        f1 = f1_score(y_true, y_pred, zero_division=0)
        rows.append({
            "Threshold": float(tau),
            "TP": int(tp),
            "FP": int(fp),
            "FN": int(fn),
            "Targeted_Customers": targeted,
            "Net_Expected_Savings": float(net_savings),
            "Gross_Saved_Value": float(gross_saved_value),
            "Intervention_Cost": float(intervention_spend),
            "F1_Score": float(f1),
        })
    return pd.DataFrame(rows)


def compute_roc_pr_data(y_true: np.ndarray, y_prob: np.ndarray) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Computes downsampled ROC and Precision-Recall curve DataFrames for Altair."""
    fpr, tpr, roc_thresh = roc_curve(y_true, y_prob)
    roc_df = pd.DataFrame({
        "FPR": fpr,
        "TPR": tpr,
        "Threshold": np.clip(roc_thresh, 0.0, 1.0),
    })
    if len(roc_df) > 250:
        idx = np.linspace(0, len(roc_df) - 1, 250, dtype=int)
        roc_df = roc_df.iloc[idx].reset_index(drop=True)

    prec, rec, pr_thresh = precision_recall_curve(y_true, y_prob)
    pr_df = pd.DataFrame({
        "Recall": rec[:-1],
        "Precision": prec[:-1],
        "Threshold": np.clip(pr_thresh, 0.0, 1.0),
    })
    if len(pr_df) > 250:
        idx = np.linspace(0, len(pr_df) - 1, 250, dtype=int)
        pr_df = pr_df.iloc[idx].reset_index(drop=True)

    return roc_df, pr_df


def get_global_feature_weights(pipeline) -> pd.DataFrame:
    """Extracts all 30 global feature weights and odds ratios from the trained pipeline."""
    preprocessor = pipeline.named_steps["preprocessor"]
    classifier = pipeline.named_steps["classifier"]
    names = preprocessor.get_feature_names_out()
    coefs = classifier.coef_[0]
    df = pd.DataFrame({
        "Feature": [format_feature_name(n) for n in names],
        "Coefficient (Log-Odds)": coefs,
        "Odds Ratio (exp(w))": np.exp(coefs),
        "Direction": np.where(coefs >= 0, "Increases Churn Odds", "Decreases Churn Odds"),
    })
    df["AbsWeight"] = df["Coefficient (Log-Odds)"].abs()
    return df.sort_values("AbsWeight", ascending=False).drop(columns=["AbsWeight"]).reset_index(drop=True)

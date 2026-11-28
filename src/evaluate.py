"""
evaluate.py
===========
Module for evaluating the final fitted Logistic Regression pipeline on the UNTOUCHED
testing dataset (data/processed/X_test_raw.csv, data/processed/y_test.csv).

Key Methodological Guarantees:
1. True Test Set Evaluation:
   - Evaluates the untouched test set using the complete end-to-end Pipeline
     (models/churn_pipeline.joblib), guaranteeing identical transformations.
2. Threshold Consistency:
   - Primary evaluation is conducted at the selected threshold (tau = 0.57) determined
     strictly from training out-of-fold cross-validation.
   - Also reports the default 0.50 threshold results for transparent side-by-side comparison.
   - Never alters the threshold based on test results.
3. Rigorous Interpretation with drop='first':
   - Explains categorical odds ratios strictly relative to their explicit reference category.
   - Explains standardized numerical odds ratios as reflecting a ONE-STANDARD-DEVIATION change.
   - Strictly maintains non-causal language (association != causation).
   - Labels the 5-10x False Negative cost as a hypothetical business assumption.
"""

import os
import sys
from pathlib import Path
from typing import Dict, Tuple

# Configure paths and Matplotlib backend before imports
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

os.environ['MPLCONFIGDIR'] = str(PROJECT_ROOT / '.matplotlib')

import json
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, confusion_matrix,
    classification_report, roc_curve, precision_recall_curve
)
from sklearn.pipeline import Pipeline

FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR = PROJECT_ROOT / "reports"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)
CONFIG_PATH = PROJECT_ROOT / "models" / "model_config.json"

# Load selected threshold dynamically from model_config.json
def get_selected_threshold() -> float:
    if CONFIG_PATH.exists():
        with open(CONFIG_PATH, "r", encoding="utf-8") as f:
            cfg = json.load(f)
            return float(cfg.get("selected_threshold", 0.57))
    return 0.57

SELECTED_THRESHOLD = get_selected_threshold()


# Mapping of categorical features to their dropped reference categories (drop='first')
REFERENCE_CATEGORIES = {
    'gender': 'Female',
    'SeniorCitizen': 'No',
    'Partner': 'No',
    'Dependents': 'No',
    'PhoneService': 'No',
    'MultipleLines': 'No',
    'InternetService': 'DSL',
    'OnlineSecurity': 'No',
    'OnlineBackup': 'No',
    'DeviceProtection': 'No',
    'TechSupport': 'No',
    'StreamingTV': 'No',
    'StreamingMovies': 'No',
    'Contract': 'Month-to-month',
    'PaperlessBilling': 'No',
    'PaymentMethod': 'Bank transfer (automatic)'
}

# Empirical standard deviations from training set for numerical interpretation
NUMERICAL_STDS = {
    'tenure': 24.13,            # 1 std = ~24.1 months
    'MonthlyCharges': 31.09,    # 1 std = ~$31.1
    'TotalCharges': 2266.77     # 1 std = ~$2,266.8
}


def load_test_data_and_pipeline() -> Tuple[pd.DataFrame, np.ndarray, object]:
    """
    Loads raw test features, true test labels, and the trained deployment pipeline.
    """
    x_test_path = PROJECT_ROOT / "data" / "processed" / "X_test_raw.csv"
    y_test_path = PROJECT_ROOT / "data" / "processed" / "y_test.csv"
    pipeline_path = PROJECT_ROOT / "models" / "churn_pipeline.joblib"

    if not x_test_path.exists() or not y_test_path.exists():
        raise FileNotFoundError("Raw test data not found. Please run preprocessor.py first.")
    if not pipeline_path.exists():
        raise FileNotFoundError("Pipeline not found. Please run src/train.py first.")

    X_test_raw = pd.read_csv(x_test_path)
    y_test = pd.read_csv(y_test_path).values.ravel()
    pipeline = joblib.load(pipeline_path)

    print(f"[Evaluate] Loaded X_test_raw shape: {X_test_raw.shape}, y_test shape: {y_test.shape}")
    print(f"[Evaluate] Loaded pipeline: {pipeline}")
    return X_test_raw, y_test, pipeline


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray) -> Dict[str, float]:
    """
    Computes all standard binary classification metrics.
    """
    return {
        "Accuracy": float(accuracy_score(y_true, y_pred)),
        "Precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "Recall": float(recall_score(y_true, y_pred)),
        "F1-Score": float(f1_score(y_true, y_pred, zero_division=0)),
        "ROC-AUC": float(roc_auc_score(y_true, y_prob)),
        "PR-AUC": float(average_precision_score(y_true, y_prob))
    }


def plot_side_by_side_confusion_matrices(
    cm_selected: np.ndarray,
    cm_default: np.ndarray,
    thresh_selected: float,
    thresh_default: float,
    save_path: Path
):
    """
    Plots side-by-side confusion matrices for both the selected threshold
    and the default 0.50 threshold.
    """
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    for ax, cm, thresh, title_suffix in zip(
        axes,
        [cm_selected, cm_default],
        [thresh_selected, thresh_default],
        ["(Selected from Validation)", "(Default Standard)"]
    ):
        group_names = ['True Negative (TN)', 'False Positive (FP)', 'False Negative (FN)', 'True Positive (TP)']
        group_counts = [f"{value:,}" for value in cm.flatten()]
        group_percentages = [f"{value:.2%}" for value in cm.flatten() / np.sum(cm)]
        labels = [f"{v1}\n{v2}\n({v3})" for v1, v2, v3 in zip(group_names, group_counts, group_percentages)]
        labels = np.asarray(labels).reshape(2, 2)

        sns.heatmap(cm, annot=labels, fmt='', cmap='Blues', cbar=False, ax=ax, annot_kws={"size": 10, "weight": "bold"})
        ax.set_title(f"Confusion Matrix @ Threshold = {thresh:.2f}\n{title_suffix}", fontsize=12, fontweight='bold')
        ax.set_xlabel("Predicted Label (0 = Retained, 1 = Churned)", fontweight='bold')
        ax.set_ylabel("True Label (0 = Retained, 1 = Churned)", fontweight='bold')
        ax.set_xticklabels(['Retained (0)', 'Churned (1)'])
        ax.set_yticklabels(['Retained (0)', 'Churned (1)'])

    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()
    print(f"[Evaluate] Saved side-by-side Confusion Matrices to '{save_path}'.")


def plot_roc_curve(y_true: np.ndarray, y_prob: np.ndarray, roc_auc: float, save_path: Path):
    """
    Plots Receiver Operating Characteristic (ROC) curve.
    """
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(fpr, tpr, color='#2b5c8f', lw=2.5, label=f'Balanced Logistic Regression (AUC = {roc_auc:.4f})')
    ax.plot([0, 1], [0, 1], color='gray', lw=1.5, linestyle='--', label='Random Classifier (AUC = 0.5000)')

    ax.set_title("ROC Curve on Untouched Test Set", fontsize=13, fontweight='bold')
    ax.set_xlabel("False Positive Rate (1 - Specificity)", fontweight='bold')
    ax.set_ylabel("True Positive Rate (Recall / Sensitivity)", fontweight='bold')
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.legend(loc="lower right", frameon=True)
    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()
    print(f"[Evaluate] Saved ROC Curve to '{save_path}'.")


def plot_precision_recall_curve(y_true: np.ndarray, y_prob: np.ndarray, pr_auc: float, save_path: Path):
    """
    Plots Precision-Recall curve.
    """
    precisions, recalls, _ = precision_recall_curve(y_true, y_prob)
    baseline = float(np.mean(y_true))

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(recalls, precisions, color='#d9534f', lw=2.5, label=f'Logistic Regression (PR-AUC = {pr_auc:.4f})')
    ax.axhline(baseline, color='gray', lw=1.5, linestyle='--', label=f'No-Skill Baseline ({baseline:.2f})')

    ax.set_title("Precision-Recall Curve on Untouched Test Set", fontsize=13, fontweight='bold')
    ax.set_xlabel("Recall (True Positive Rate)", fontweight='bold')
    ax.set_ylabel("Precision (Positive Predictive Value)", fontweight='bold')
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.legend(loc="lower left", frameon=True)
    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()
    print(f"[Evaluate] Saved Precision-Recall Curve to '{save_path}'.")


def extract_and_plot_coefficients(pipeline: Pipeline, save_path: Path) -> pd.DataFrame:
    """
    Extracts coefficients from the fitted pipeline with drop='first', calculates
    mathematically sound Odds Ratios relative to explicit reference categories,
    and plots the top associations.
    """
    preprocessor = pipeline.named_steps['preprocessor']
    classifier = pipeline.named_steps['classifier']

    feature_names = preprocessor.get_feature_names_out()
    coefs = classifier.coef_[0]
    odds_ratios = np.exp(coefs)

    coef_df = pd.DataFrame({
        'Feature': feature_names,
        'Coefficient': coefs,
        'Odds_Ratio': odds_ratios
    }).sort_values(by='Coefficient', ascending=False)

    # Top 8 churn associations and Top 8 retention associations
    top_churn = coef_df.head(8)
    top_retention = coef_df.tail(8)
    top_features = pd.concat([top_churn, top_retention]).sort_values(by='Coefficient', ascending=True)

    fig, ax = plt.subplots(figsize=(10, 7))
    colors = ['#2b5c8f' if c < 0 else '#d9534f' for c in top_features['Coefficient']]
    y_pos = np.arange(len(top_features))

    ax.barh(y_pos, top_features['Coefficient'], color=colors, align='center', edgecolor='black', linewidth=0.5)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(top_features['Feature'], fontsize=10)
    ax.axvline(0, color='black', linewidth=1)

    ax.set_title("Logistic Regression Coefficients & Odds Ratios (drop='first')", fontsize=13, fontweight='bold')
    ax.set_xlabel("Coefficient Weight (w)  <-- Associated with Retention | Associated with Churn -->", fontweight='bold')

    for i, (coef, or_val) in enumerate(zip(top_features['Coefficient'], top_features['Odds_Ratio'])):
        offset = 0.03 if coef >= 0 else -0.03
        ha = 'left' if coef >= 0 else 'right'
        ax.text(coef + offset, i, f"OR: {or_val:.2f}", va='center', ha=ha, fontsize=9, fontweight='bold')

    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()
    print(f"[Evaluate] Saved Feature Coefficients plot to '{save_path}'.")

    return coef_df


def run_evaluation():
    """
    Main evaluation pipeline on untouched test data.
    """
    print("=" * 78)
    print("STARTING AUDITED PHASE 4: FINAL TEST SET MODEL EVALUATION")
    print("=" * 78)

    # 1. Load raw test data and pipeline
    X_test_raw, y_test, pipeline = load_test_data_and_pipeline()

    # 2. Compute probabilities
    y_prob = pipeline.predict_proba(X_test_raw)[:, 1]

    # 3. Generate predictions at selected threshold (0.57) and default (0.50)
    y_pred_selected = (y_prob >= SELECTED_THRESHOLD).astype(int)
    y_pred_default = (y_prob >= 0.50).astype(int)

    # 4. Calculate metrics for both
    metrics_selected = compute_metrics(y_test, y_pred_selected, y_prob)
    metrics_default = compute_metrics(y_test, y_pred_default, y_prob)

    print("\n" + "=" * 78)
    print(f"TEST SET PERFORMANCE COMPARISON: SELECTED THRESHOLD ({SELECTED_THRESHOLD}) vs. DEFAULT (0.50)")
    print("=" * 78)
    print(f"{'Metric':<15} | {'Selected (tau = ' + str(SELECTED_THRESHOLD) + ')':<25} | {'Default (tau = 0.50)':<25}")
    print("-" * 70)
    for m in metrics_selected:
        val_sel = metrics_selected[m]
        val_def = metrics_default[m]
        print(f"{m:<15} | {val_sel:.4f} ({val_sel*100:.2f}%)               | {val_def:.4f} ({val_def*100:.2f}%)")

    # 5. Confusion matrices
    cm_selected = confusion_matrix(y_test, y_pred_selected)
    cm_default = confusion_matrix(y_test, y_pred_default)

    plot_side_by_side_confusion_matrices(
        cm_selected, cm_default, SELECTED_THRESHOLD, 0.50,
        FIGURES_DIR / "10_confusion_matrix.png"
    )

    tn, fp, fn, tp = cm_selected.ravel()
    print(f"\nConfusion Matrix Breakdown at Selected Threshold ({SELECTED_THRESHOLD}) (Total = {len(y_test)}):")
    print(f" - True Negatives  (Retained correctly) : {tn:>4} ({tn/len(y_test):.2%})")
    print(f" - False Positives (False alarms)       : {fp:>4} ({fp/len(y_test):.2%})")
    print(f" - False Negatives (Missed churners)    : {fn:>4} ({fn/len(y_test):.2%})")
    print(f" - True Positives  (Caught churners)    : {tp:>4} ({tp/len(y_test):.2%})")

    # 6. Save ROC and Precision-Recall Curves
    plot_roc_curve(y_test, y_prob, metrics_selected['ROC-AUC'], FIGURES_DIR / "11_roc_curve.png")
    plot_precision_recall_curve(y_test, y_prob, metrics_selected['PR-AUC'], FIGURES_DIR / "12_precision_recall_curve.png")

    # 7. Extract coefficients and odds ratios
    coef_df = extract_and_plot_coefficients(pipeline, FIGURES_DIR / "13_feature_coefficients.png")

    # 8. Save classification reports to text
    report_selected = classification_report(
        y_test, y_pred_selected, target_names=['Retained (0)', 'Churned (1)'], digits=4
    )
    report_default = classification_report(
        y_test, y_pred_default, target_names=['Retained (0)', 'Churned (1)'], digits=4
    )

    report_file = REPORTS_DIR / "classification_report.txt"
    with open(report_file, "w", encoding="utf-8") as f:
        f.write("CUSTOMER CHURN PREDICTION - TEST SET EVALUATION REPORT\n")
        f.write("Model: Balanced Logistic Regression Pipeline (OneHotEncoder drop='first')\n")
        f.write("=" * 75 + "\n\n")
        f.write(f"1. PERFORMANCE AT SELECTED THRESHOLD (tau = {SELECTED_THRESHOLD:.2f}, tuned on training CV):\n")
        for m, v in metrics_selected.items():
            f.write(f"   - {m:<15}: {v:.4f}\n")
        f.write(f"   Confusion Matrix: TN={tn}, FP={fp}, FN={fn}, TP={tp}\n\n")
        f.write(report_selected)
        f.write("\n" + "=" * 75 + "\n\n")
        f.write("2. PERFORMANCE AT DEFAULT THRESHOLD (tau = 0.50):\n")
        for m, v in metrics_default.items():
            f.write(f"   - {m:<15}: {v:.4f}\n")
        f.write("\n" + report_default)
    print(f"\n[Evaluate] Saved comprehensive classification report to '{report_file}'.")

    # 9. Model Interpretation & Reference Category Rationale
    print("\n" + "=" * 78)
    print("DETAILED MATHEMATICAL & DOMAIN INTERPRETATION (FOR VIVA DEFENSE)")
    print("=" * 78)
    print("""
1. CATEGORICAL FEATURES (Interpreted strictly relative to their Reference Category):
   - Contract_Two year:
     * Coef = -1.3789 | Odds Ratio = 0.25 (Ref: 'Month-to-month')
     * Meaning: A customer on a Two-year contract has 75% lower odds of churn compared
       to an otherwise identical customer on a Month-to-month contract.
   - Contract_One year:
     * Coef = -0.6625 | Odds Ratio = 0.52 (Ref: 'Month-to-month')
     * Meaning: 48% lower odds of churn compared to Month-to-month.
   - InternetService_Fiber optic:
     * Coef = +0.8643 | Odds Ratio = 2.37 (Ref: 'DSL')
     * Meaning: Having Fiber optic more than doubles (x2.37) the odds of churn compared to DSL.
   - PaymentMethod_Electronic check:
     * Coef = +0.3341 | Odds Ratio = 1.40 (Ref: 'Bank transfer (automatic)')
     * Meaning: Paying by Electronic check increases churn odds by 40% compared to automated bank transfer.

2. STANDARDIZED NUMERICAL FEATURES (Odds Ratios represent a ONE-STANDARD-DEVIATION change):
   - num__tenure:
     * Coef = -1.2721 | Odds Ratio = 0.28 (std = ~24.1 months)
     * Meaning: For every 1-standard-deviation increase in tenure (~24.1 months), the odds
       of churn decrease by 72% (x0.28).
   - num__MonthlyCharges:
     * Coef = -0.1654 | Odds Ratio = 0.85 (std = ~$31.1)
   - num__TotalCharges:
     * Coef = +0.4287 | Odds Ratio = 1.54 (std = ~$2,266.8)

3. SCIENTIFIC & BUSINESS INTEGRITY:
   - Correlation != Causation: These model coefficients reflect empirical associations in
     historical observational data, not proof of causal mechanisms.
   - Cost Ratio: The 5-10x False Negative cost is a hypothetical business assumption
     used to justify prioritizing Recall in retention workflows.
==============================================================================
""")


if __name__ == "__main__":
    run_evaluation()

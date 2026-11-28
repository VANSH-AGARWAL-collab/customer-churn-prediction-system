# Customer Churn Prediction System using Logistic Regression

An end-to-end, reproducible, and methodologically rigorous Machine Learning college project that predicts the likelihood of customer churn in a telecommunications subscription service. Built with Python, Scikit-Learn, Pandas, NumPy, and Streamlit.

---

## Table of Contents
1. [Project Overview](#project-overview)
2. [Key Results & Evaluation Summary](#key-results--evaluation-summary)
3. [Project Directory Architecture](#project-directory-architecture)
4. [Environment Setup & Installation](#environment-setup--installation)
5. [How to Run the Project](#how-to-run-the-project)
6. [Complete Prediction & Data Pipeline Flow](#complete-prediction--data-pipeline-flow)
7. [Source Code Module Overview](#source-code-module-overview)
8. [Streamlit Web Application Guide](#streamlit-web-application-guide)
9. [Methodological Highlights & Scientific Nuances](#methodological-highlights--scientific-nuances)
10. [Project Limitations & Future Directions](#project-limitations--future-directions)
11. [Academic Documentation Links](#academic-documentation-links)

---

## 1. Project Overview

Customer churn occurs when customers terminate their recurring subscription or contract. For subscription businesses, acquiring new customers costs significantly more than retaining existing ones. 

This project implements a complete, leak-free machine learning workflow:
- **Dataset**: IBM Telco Customer Churn dataset (7,043 rows, 21 columns).
- **Core Algorithm**: Binary **Logistic Regression** configured with `class_weight='balanced'`.
- **Target Variable**: `Churn` (1 = Churned, 0 = Retained) with a ~3:1 class imbalance (26.54% churn vs. 73.46% retained).
- **Decision Threshold**: Tuned to **$\tau = 0.57$** strictly via out-of-fold cross-validation on training data to optimize F1-score and balance precision vs. recall.
- **Web Interface**: Interactive Streamlit dashboard for real-time customer profiling, input validation, log-odds contribution explanations, and performance auditing.

---

## 2. Key Results & Evaluation Summary

### A. Leak-Free 5-Fold Stratified Cross-Validation (Training Set Only)
| Model Candidate | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Dummy (Majority Baseline)** | 0.7346 $\pm$ 0.0001 | 0.0000 $\pm$ 0.0000 | 0.0000 $\pm$ 0.0000 | 0.0000 $\pm$ 0.0000 | 0.5000 $\pm$ 0.0000 |
| **Logistic Regression (`class_weight=None`)** | 0.8028 $\pm$ 0.0123 | 0.6546 $\pm$ 0.0276 | 0.5445 $\pm$ 0.0407 | 0.5938 $\pm$ 0.0303 | 0.8462 $\pm$ 0.0126 |
| **Logistic Regression (`class_weight='balanced'`)** | 0.7497 $\pm$ 0.0146 | 0.5185 $\pm$ 0.0181 | **0.8020 $\pm$ 0.0379** | **0.6296 $\pm$ 0.0226** | 0.8459 $\pm$ 0.0124 |

*Selection Justification*: The balanced model lifts Recall from 54.45% to **80.20%** and improves F1-score from 0.5938 to **0.6296** on cross-validation, aligning with customer retention goals where missing an at-risk customer carries severe business consequences.

### B. Held-Out Test Set Evaluation (1,409 Unseen Customers)
The final model was evaluated on the untouched test split at the validation-selected threshold ($\tau = 0.57$) alongside the default threshold ($\tau = 0.50$):

| Metric | Selected Threshold ($\tau = 0.57$) | Default Threshold ($\tau = 0.50$) | Metric Definition |
| :--- | :---: | :---: | :--- |
| **Accuracy** | **76.44%** | 73.81% | Overall correct predictions |
| **Precision** | **54.15%** | 50.43% | Churn prediction accuracy (controls false alarms) |
| **Recall (Sensitivity)** | **73.26%** | 78.34% | Churners successfully identified |
| **F1-Score** | **0.6227** | 0.6136 | Harmonic mean balancing precision and recall |
| **ROC-AUC** | **0.8417** | 0.8417 | Global discriminative ranking capacity |
| **PR-AUC** | **0.6331** | 0.6331 | Area under Precision-Recall curve (Baseline = 26.54%) |

#### Held-Out Test Confusion Matrix ($\tau = 0.57$):
- **True Negatives (TN)**: 803 (56.99%) — Retained customers correctly classified.
- **False Positives (FP)**: 232 (16.47%) — Retained customers flagged for proactive care.
- **False Negatives (FN)**: 100 (7.10%) — Churners missed.
- **True Positives (TP)**: 274 (19.45%) — Churners successfully intercepted.

---

## 3. Project Directory Architecture

```text
SEM 3 project/
│
├── .gitignore                          # Ignores virtual environments, caches, OS artifacts, secrets
├── requirements.txt                    # Explicit dependencies (pandas, scikit-learn, altair, streamlit)
├── README.md                           # Main project documentation
│
├── .streamlit/
│   └── config.toml                     # Native Light Executive theme defaults & server settings
│
├── data/
│   ├── raw/
│   │   └── Telco-Customer-Churn.csv    # Original unmodified raw dataset (7,043 rows)
│   └── processed/
│       ├── X_train_raw.csv             # Un-transformed training features (80% split)
│       ├── X_test_raw.csv              # Un-transformed testing features (20% split)
│       ├── X_train.csv                 # Transformed training features (30 features)
│       ├── X_test.csv                  # Transformed testing features (30 features)
│       ├── y_train.csv                 # Training target labels
│       └── y_test.csv                  # Testing target labels
│
├── notebooks/
│   └── eda.ipynb                       # 33-cell executed Jupyter notebook with embedded figures
│
├── src/
│   ├── __init__.py                     # Package marker
│   ├── data_loader.py                  # Ingestion, validation, TotalCharges cleaning
│   ├── preprocessor.py                 # ColumnTransformer (StandardScaler + OneHotEncoder drop='first')
│   ├── train.py                        # Leak-free CV, threshold tuning, pipeline serialization
│   ├── evaluate.py                     # Held-out test evaluation, metric generation, plots
│   ├── generate_eda.py                 # EDA figure generation script
│   ├── build_eda_notebook.py           # Executed EDA notebook generator
│   └── verify_dataset.py               # Raw dataset sanity verification script
│
├── models/
│   ├── churn_pipeline.joblib           # Complete end-to-end deployment pipeline
│   ├── preprocessor.joblib             # Fitted ColumnTransformer stage
│   ├── logistic_model.joblib           # Trained LogisticRegression estimator
│   └── model_config.json               # Model metadata & selected threshold (tau = 0.57)
│
├── reports/
│   ├── classification_report.txt       # Held-out test classification report text
│   └── figures/                        # Generated evaluation & EDA charts
│       ├── 01_churn_distribution.png
│       ├── 02_gender_vs_churn.png
│       ├── 03_contract_vs_churn.png
│       ├── 04_tenure_vs_churn.png
│       ├── 05_monthly_charges_vs_churn.png
│       ├── 06_internet_service_vs_churn.png
│       ├── 07_payment_method_vs_churn.png
│       ├── 08_numerical_correlation_heatmap.png
│       ├── 09_tenure_charges_churn_relationship.png
│       ├── 10_confusion_matrix.png
│       ├── 11_roc_curve.png
│       ├── 12_precision_recall_curve.png
│       ├── 13_feature_coefficients.png
│       └── 14_threshold_analysis_validation.png
│
├── app/
│   ├── __init__.py                     # App package marker
│   ├── app.py                          # 6-workspace interactive Streamlit web dashboard
│   ├── analytics_engine.py             # Inference, validation, counterfactuals, cohort twins, ROI & batch scoring
│   ├── charts.py                       # Theme-adaptive interactive Altair charts
│   └── styles.py                       # Light/Dark CSS themes, inline SVG gauge, KPI grid & HTML dossier export
│
├── tests/
│   └── test_app_logic.py               # Test suite for profiles, threshold loading & validation
│
└── docs/
    ├── PROJECT_REPORT.md               # Detailed academic project report
    ├── VIVA_QA.md                      # Comprehensive viva defense Q&A guide
    └── PROJECT_WALKTHROUGH.md          # Step-by-step reproduction and verification guide
```

---

## 4. Environment Setup & Installation

### Prerequisites
- Python 3.11.x installed on your operating system.
- PowerShell or Terminal.

### Windows Setup Instructions:
1. Open PowerShell and navigate to the project directory:
   ```powershell
   cd "e:\SEM 3 project"
   ```

2. Create a virtual environment:
   ```powershell
   python -m venv venv
   ```

3. Activate the virtual environment:
   ```powershell
   .\venv\Scripts\Activate.ps1
   ```

4. Install required dependencies:
   ```powershell
   .\venv\Scripts\pip.exe install -r requirements.txt
   ```

---

## 5. How to Run the Project

Execute each stage sequentially from PowerShell:

### Step 1: Preprocess Data & Generate Splits
```powershell
.\venv\Scripts\python.exe src/preprocessor.py
```
*Outputs*: Saves `X_train_raw.csv`, `X_test_raw.csv`, `X_train.csv`, `X_test.csv`, `y_train.csv`, `y_test.csv` in `data/processed/`, and `models/preprocessor.joblib`.

### Step 2: Train Model & Select Threshold (Leak-Free)
```powershell
.\venv\Scripts\python.exe src/train.py
```
*Outputs*: Performs 5-fold cross-validation on `X_train_raw`, tunes threshold to $\tau = 0.57$ via out-of-fold validation, fits on full training split, and saves `models/churn_pipeline.joblib` and `models/model_config.json`.

### Step 3: Evaluate on Held-Out Test Set
```powershell
.\venv\Scripts\python.exe src/evaluate.py
```
*Outputs*: Evaluates `models/churn_pipeline.joblib` on `X_test_raw` at $\tau = 0.57$ and $\tau = 0.50$, saves test confusion matrix, ROC curve, PR curve, coefficient plot, and `reports/classification_report.txt`.

### Step 4: Run Verification Test Suite
```powershell
.\venv\Scripts\python.exe tests/test_app_logic.py
```
*Outputs*: Verifies threshold loading, high-probability profile, low-probability profile, moderate-risk profile, service validation rules, and log-odds explanations.

### Step 5: Launch the Streamlit Web Application
```powershell
.\venv\Scripts\python.exe -m streamlit run app/app.py
```
*Outputs*: Starts the local web server at `http://localhost:8501`.

### Cloud Deployment (Streamlit Community Cloud)
- Push the repository (including `.streamlit/config.toml`, `models/`, `data/`, and `reports/`) to GitHub.
- Set **Main file path** to `app/app.py` and select **Python 3.11** under Advanced settings.

---

## 6. Complete Prediction & Data Pipeline Flow

```
[Raw Customer Input (19 Features)]
              │
              ▼
   [app/app.py Validation Engine]
   (Enforces service & billing logic)
              │
              ▼
[models/churn_pipeline.joblib]
  ├── Stage 1: ColumnTransformer (Fitted on Training Split Only)
  │     ├── StandardScaler (3 features: tenure, MonthlyCharges, TotalCharges)
  │     └── OneHotEncoder(drop='first') (16 features -> 27 dummy columns)
  │
  └── Stage 2: Balanced LogisticRegression Estimator
        ├── Compute Log-Odds: z = w^T x + b  (b = -0.7068)
        └── Compute Probability: p = 1 / (1 + e^-z)
              │
              ▼
[Decision Engine in Streamlit App]
  ├── Classification: is_churn = (p >= 0.57) -> Class 1 (Churn Risk) vs. Class 0 (Retained)
  ├── Risk Tier: Low (<35%), Moderate (35%-57%), High (>=57%)
  └── Log-Odds Contribution Breakdown: Delta z_i = w_i * x_i
```

---

## 7. Source Code Module Overview

- **`src/data_loader.py`**: Reads raw data without modifying the source CSV. Validates 21 expected columns, checks duplicates, checks that the 11 blank `TotalCharges` records have `tenure == 0` and imputes `0.0`, standardizes `SeniorCitizen` to `'No'/'Yes'`, and drops `customerID`.
- **`src/preprocessor.py`**: Separates $X$ and $y$, maps target `Churn` to 0/1, detects numerical and categorical features programmatically, creates an 80:20 stratified split (`random_state=42`), applies `StandardScaler` and `OneHotEncoder(drop='first', handle_unknown='ignore')`, and exports both raw and processed splits.
- **`src/train.py`**: Implements 5-fold cross-validation using an initially unfitted `Pipeline` on raw training data to prevent preprocessing leakage. Performs threshold tuning on out-of-fold predictions ($\tau^* = 0.57$), fits the final model on full training data, and exports `models/churn_pipeline.joblib` and `models/model_config.json`.
- **`src/evaluate.py`**: Evaluates the saved pipeline on the held-out test set (`X_test_raw`), computes metrics at both $\tau = 0.57$ and $\tau = 0.50$, extracts odds ratios relative to explicit reference categories, and generates evaluation plots.
- **`app/app.py`**: 6-workspace interactive Streamlit web application featuring a Light/Dark theme toggle, live global threshold control ($\tau$), smart cascading profile inputs, and interactive visualizations.
- **`app/analytics_engine.py`**: Core inference helpers, input validation (`validate_customer_inputs`), log-odds explanations, counterfactual path optimization, nearest-neighbor cohort twin matching, batch CSV scoring, and business ROI simulation.
- **`app/charts.py`**: Theme-adaptive interactive Altair charts for log-odds waterfalls, the Sigmoid explorer, What-If comparisons, EDA distributions, confusion matrices, ROC/PR curves, and ROI curves.
- **`app/styles.py`**: Dual Light Executive / Dark Slate CSS themes, animated inline SVG radial churn gauge, pure-CSS KPI grid, and printable HTML Customer Risk Dossier generator.

---

## 8. Streamlit Web Application Guide

The application provides **6 interactive workspaces** via the top navigation bar, along with a **Light / Dark Slate** theme toggle and **live decision threshold slider ($\tau$)** in the sidebar:
1. **📈 Dashboard**: Pure-CSS KPI strip (`7,043` customers, `26.54%` churn rate, `5,174` retained, `$139,131/mo` churned revenue), core analytical summary, historical churn associations, and calibration notes.
2. **🎯 Predictor**: Split workspace with a 3-tab smart cascading input panel (`Contract & Billing`, `Services & Add-ons`, `Demographics`), demonstration presets, an animated inline SVG radial gauge, and 5 analysis tabs:
   - *Log-Odds & Sigmoid*: Diverging contribution bar chart + live Sigmoid curve explorer marking the customer's $(z, \hat{p})$ position.
   - *What-If Simulator*: Live contract, payment, discount, and add-on intervention toggles with Before vs. After comparisons.
   - *Path to Retention*: Counterfactual optimizer ranking minimal actionable interventions below threshold.
   - *Cohort Twins*: Top 5 nearest historical Telco neighbors in standardized feature space with actual historical churn outcomes.
   - *Export Dossier*: One-click download of a standalone printable `.html` Customer Risk & Retention Action Dossier.
3. **🆚 A vs B**: Side-by-side customer profile battle mode with dual radial gauges, risk gap metrics, and overlaid log-odds driver comparisons.
4. **📂 Batch CSV**: Bulk CSV scoring (plus a 100-customer held-out demo loader and 10-row CSV template), validation status flags, risk tier filtering, monthly revenue-at-risk KPIs, and scored CSV export.
5. **📊 Analytics**: Interactive Altair EDA charts filtered live by Contract Type and Internet Service directly from the 7,043-row dataset, plus archived Matplotlib figures in `reports/figures/`.
6. **🔬 Model Lab**: Live threshold sandbox across the `1,409` held-out test records (dynamic Confusion Matrix, Accuracy, Precision, Recall, F1, ROC/PR operating points), a **Business ROI & Cost-Benefit Calculator** (LTV, offer cost, acceptance rate), and global feature weights / odds ratios.

---

## 9. Methodological Highlights & Scientific Nuances

- **Prevention of Data Leakage**:
  - The test set was partitioned first and kept strictly untouched until final evaluation.
  - Cross-validation utilized an unfitted `Pipeline`, ensuring scalers and encoders were fitted only on the 4/5 training subset of each fold.
  - The decision threshold ($\tau = 0.57$) was selected using training out-of-fold predictions only.
- **Categorical Encoding with Reference Categories (`drop='first'`)**:
  - Dropping the first dummy avoids exact multicollinearity (dummy variable trap).
  - Odds ratios are interpreted relative to explicit reference categories (e.g., `Contract_Two year` $\text{OR} = 0.25$ relative to `Month-to-month`).
- **Standardized Numerical Features**:
  - Numerical features were standardized to mean 0, variance 1.
  - Numerical odds ratios reflect a **one-standard-deviation increase** ($\Delta z = +1$), not a 1-unit raw change (e.g., $\sigma_{\text{tenure}} = 24.13$ months).
- **Association vs. Causation**:
  - All model weights and EDA findings represent statistical associations in historical observational data, not proof of causal relationships.
- **Probability Calibration Caveat**:
  - While Logistic Regression outputs numbers between 0 and 1 via the sigmoid function, empirical calibration (Brier score, calibration curves) was not independently evaluated. Probabilities represent relative model-estimated likelihood scores.

---

## 10. Project Limitations & Future Directions

- **Linearity Constraint**: Logistic Regression assumes a linear relationship between features and the log-odds of churn. It does not automatically capture non-linear interactions without explicit polynomial or interaction terms.
- **Cross-Sectional Snapshot**: The Telco dataset is a static cohort. In production, longitudinal time-series data capturing recurring usage patterns would enhance prediction.
- **Lack of Empirical Calibration**: Future work could apply Platt scaling or isotonic regression to empirically calibrate output probabilities against observed event rates.
- **Cost-Benefit Optimization**: The 5–10x false-negative cost ratio is a hypothetical business assumption. In real-world deployment, exact intervention costs and customer lifetime value (LTV) should define the threshold.

---

## 11. Academic Documentation Links

For comprehensive academic details, viva defense preparation, and reproduction steps:
- [Detailed Project Report](file:///e:/SEM%203%20project/docs/PROJECT_REPORT.md)
- [Comprehensive Viva Defense Q&A Guide](file:///e:/SEM%203%20project/docs/VIVA_QA.md)
- [Step-by-Step Project Walkthrough](file:///e:/SEM%203%20project/docs/PROJECT_WALKTHROUGH.md)

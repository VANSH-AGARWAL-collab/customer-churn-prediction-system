# Step-by-Step Project Walkthrough & Verification Guide

This document provides a complete, sequential walkthrough to set up, reproduce, test, and demonstrate the **Customer Churn Prediction System** on a Windows environment.

---

## 1. Environment Setup

### 1.1 Open PowerShell & Navigate to Workspace
Open Windows PowerShell (Run as Administrator if your execution policy requires it):
```powershell
cd "e:\SEM 3 project"
```

### 1.2 Initialize the Python Virtual Environment
Verify your installed Python version (requires Python 3.11):
```powershell
python --version
# Expected Output: Python 3.11.x
```

Create the isolated virtual environment:
```powershell
python -m venv venv
```

### 1.3 Activate the Virtual Environment
```powershell
.\venv\Scripts\Activate.ps1
```
*(If you encounter an execution policy error in PowerShell, run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` first).*

### 1.4 Install Core Dependencies
Install the strictly necessary libraries defined in `requirements.txt`:
```powershell
.\venv\Scripts\pip.exe install -r requirements.txt
```

Verify installed packages:
```powershell
.\venv\Scripts\pip.exe list
```
Key packages verified:
- `pandas>=2.0.0`
- `numpy>=1.24.0`
- `scikit-learn>=1.3.0`
- `matplotlib>=3.7.0`
- `seaborn>=0.12.0`
- `joblib>=1.3.0`
- `streamlit>=1.28.0`

---

## 2. Step-by-Step Pipeline Execution

### Step 2.1: Verify Raw Dataset
Execute the initial data verification script:
```powershell
.\venv\Scripts\python.exe src/verify_dataset.py
```
**Checkpoint Verification**:
- Total Rows: `7,043`
- Total Columns: `21`
- Target Distribution: `No`: 5,174 (73.46%), `Yes`: 1,869 (26.54%)

---

### Step 2.2: Data Preprocessing & Stratified Splitting
Execute the preprocessing module:
```powershell
.\venv\Scripts\python.exe src/preprocessor.py
```
**What this script executes**:
1. Checks for duplicates (0 found).
2. Verifies the 11 blank `TotalCharges` records have `tenure == 0` and imputes `0.0`.
3. Standardizes `SeniorCitizen` to `'No'/'Yes'` and drops `customerID`.
4. Performs an 80:20 stratified split (`random_state=42`).
5. Fits `ColumnTransformer` with `StandardScaler` and `OneHotEncoder(drop='first')` strictly on `X_train`.
6. Saves raw and preprocessed splits in `data/processed/`.

**Checkpoint Verification**:
- `X_train_raw shape`: `(5634, 19)`
- `X_test_raw shape`: `(1409, 19)`
- `X_train (encoded) shape`: `(5634, 30)` (30 features with `drop='first'`)
- `X_test (encoded) shape`: `(1409, 30)`
- Saved artifact: `models/preprocessor.joblib`

---

### Step 2.3: Leak-Free Model Training & Threshold Tuning
Execute the training module:
```powershell
.\venv\Scripts\python.exe src/train.py
```
**What this script executes**:
1. Loads un-transformed `X_train_raw.csv` and `y_train.csv`.
2. Evaluates `DummyClassifier`, `LogisticRegression(class_weight=None)`, and `LogisticRegression(class_weight='balanced')` via 5-Fold Stratified Cross-Validation using an unfitted `Pipeline`.
3. Computes out-of-fold predicted probabilities across training folds.
4. Tunes classification threshold to **$\tau = 0.57$** (maximizing validation F1-score to 0.6367).
5. Fits the final pipeline on the complete raw training split.
6. Saves `models/churn_pipeline.joblib` and `models/model_config.json`.

**Checkpoint Verification**:
- Cross-Validation Balanced Model Recall: `0.8020 (+/- 0.0379)`
- Selected Decision Threshold: `tau = 0.57`
- Saved artifacts: `models/churn_pipeline.joblib`, `models/model_config.json`, `reports/figures/14_threshold_analysis_validation.png`

---

### Step 2.4: Held-Out Test Set Evaluation
Execute the evaluation module:
```powershell
.\venv\Scripts\python.exe src/evaluate.py
```
**What this script executes**:
1. Loads untouched `X_test_raw.csv` and `y_test.csv` (1,409 unseen customers).
2. Loads `models/churn_pipeline.joblib` and dynamically reads `selected_threshold` from `models/model_config.json`.
3. Evaluates predictions at selected threshold $\tau = 0.57$ and default threshold $\tau = 0.50$.
4. Generates side-by-side Confusion Matrices, ROC Curve, Precision-Recall Curve, and Feature Coefficients.
5. Saves the complete classification report to `reports/classification_report.txt`.

**Checkpoint Verification**:
- Accuracy: `76.44%`
- Precision: `54.15%`
- Recall: `73.26%`
- F1-Score: `0.6227`
- ROC-AUC: `0.8417`
- PR-AUC: `0.6331`
- Confusion Matrix: `TN=803, FP=232, FN=100, TP=274`

---

### Step 2.5: Automated Test Suite Execution
Execute the test suite to verify application logic:
```powershell
.\venv\Scripts\python.exe tests/test_app_logic.py
```
**Verification Checklist**:
- [x] Test 1: Threshold dynamically loaded from `models/model_config.json` (`tau = 0.57`).
- [x] Test 2: High-Probability customer profile evaluated (`92.36%` churn probability $\rightarrow$ Class 1).
- [x] Test 3: Low-Probability customer profile evaluated (`2.17%` churn probability $\rightarrow$ Class 0).
- [x] Test 4: Moderate-Risk customer profile evaluated (`50.45%` $\rightarrow$ Class 0, Moderate Risk Tier).
- [x] Test 5: Logical validation catches all 4 invalid service & billing conflicts.
- [x] Test 6: Feature log-odds contributions render properly with intercept exclusion.

---

## 3. Launching and Testing the Streamlit Web Application

### 3.1 Start the Application Server
Run Streamlit from the activated virtual environment:
```powershell
.\venv\Scripts\python.exe -m streamlit run app/app.py
```
Your default web browser will automatically open:
```text
http://localhost:8501
```

---

### 3.2 Testing the Application Features

#### Test Case 1: Executive Dashboard (View 1)
1. Select **"📈 Dashboard"** from the sidebar navigation.
2. Verify the 4 metric cards:
   - Total Customers: `7,043`
   - Overall Churn Rate: `26.54%`
   - Retained Customers: `5,174`
   - Churned Customers: `1,869`
3. Verify the educational callout explaining that Logistic Regression outputs sigmoid probability estimates whose empirical calibration has not been independently evaluated.

#### Test Case 2: High-Risk Profile (View 2)
1. Select **"🎯 Customer Churn Prediction"** from the sidebar.
2. Select the preset: **"⚠️ High-Probability Profile (Fiber Optic, Month-to-Month, Low Tenure)"**.
3. Click **"🔮 Generate Prediction"**.
4. **Expected Results**:
   - Estimated Churn Probability: **`92.4%`**
   - Binary Decision: **`Class 1: Predicted Churn Risk`**
   - Application Risk Tier: **`High Risk Tier`** (Red indicator)
   - Top log-odds drivers: `tenure` (+1.435), `InternetService: Fiber optic` (+1.222), `PaymentMethod: Electronic check` (+0.402).

#### Test Case 3: Low-Risk Profile (View 2)
1. In the preset dropdown, select: **"✅ Low-Probability Profile (2-Year Contract, Automatic Pay, High Tenure)"**.
2. Click **"🔮 Generate Prediction"**.
3. **Expected Results**:
   - Estimated Churn Probability: **`2.2%`**
   - Binary Decision: **`Class 0: Predicted Retained`**
   - Application Risk Tier: **`Low Risk Tier`** (Green indicator)
   - Top retention drivers: `Contract: Two year`, `tenure`, `PaymentMethod: Credit card (automatic)`.

#### Test Case 4: Moderate-Risk Profile (View 2)
1. In the preset dropdown, select: **"⚖️ Moderate-Risk Profile (DSL, Month-to-Month, Tenure: 18 mo, Mailed Check)"**.
2. Click **"🔮 Generate Prediction"**.
3. **Expected Results**:
   - Estimated Churn Probability: **`50.5%`**
   - Binary Decision ($\tau = 0.57$): **`Class 0: Predicted Retained`** (since $50.5\% < 57\%$).
   - Application Risk Tier: **`Moderate Risk Tier`** (Amber indicator, since $35\% \le p < 57\%$).
   - *Viva Demonstration*: This cleanly demonstrates the separation between the binary threshold classification and the operational risk tier.

#### Test Case 5: Logical Validation Engine (View 2)
1. Set **Internet Service** to `'No'`.
2. Change **Online Security** to `'Yes'`.
3. Click **"🔮 Generate Prediction"**.
4. **Expected Result**: An error message appears blocking prediction:  
   *"Logical Conflict: When Internet Service is 'No', 'OnlineSecurity' must be set to 'No internet service'."*
5. Set **Tenure** to `0` and **Total Charges** to `100.0`.
6. Click **"🔮 Generate Prediction"**.
7. **Expected Result**: An error message appears:  
   *"Logical Conflict: For brand-new customers with tenure = 0 months, Total Charges must be 0.0."*

#### Test Case 6: Model Performance & Held-Out Test Audit (View 4)
1. Select **"🔬 Model Performance"** from the sidebar.
2. Verify all held-out test metric cards:
   - Accuracy: `76.44%`
   - Precision: `54.15%`
   - Recall: `73.26%`
   - F1-Score: `0.6227`
   - ROC-AUC: `0.8417`
   - PR-AUC: `0.6331`
3. Inspect the side-by-side Confusion Matrix plot comparing threshold `0.57` vs. `0.50`.

---

## 4. Troubleshooting Common Issues

### Issue 1: PowerShell Script Execution Policy
- *Symptom*: Running `.\venv\Scripts\Activate.ps1` produces a script execution restricted error.
- *Solution*: Run:
  ```powershell
  Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
  .\venv\Scripts\Activate.ps1
  ```

### Issue 2: Matplotlib Cache Directory Permission Notice
- *Symptom*: Notice stating `mkdir -p failed for path C:\Users\...\AppData\Local\matplotlib`.
- *Solution*: Already handled in the codebase. All source files explicitly configure:
  ```python
  os.environ['MPLCONFIGDIR'] = str(PROJECT_ROOT / '.matplotlib')
  ```

### Issue 3: Streamlit Port Conflict (Port 8501 in use)
- *Symptom*: Streamlit fails to bind to port 8501.
- *Solution*: Specify an alternative port:
  ```powershell
  .\venv\Scripts\python.exe -m streamlit run app/app.py --server.port 8502
  ```

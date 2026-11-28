# Academic Project Report: Customer Churn Prediction System using Logistic Regression

**Project Title**: Customer Churn Prediction System using Logistic Regression  
**Course Context**: SEM 3 Academic Capstone Project  
**Core Technologies**: Python 3.11, Scikit-Learn, Pandas, NumPy, Matplotlib, Seaborn, Streamlit  
**Status**: Completed, Audited & Verified  

---

## Executive Summary

This project develops an interpretable, reproducible machine learning system to predict customer churn for a telecommunications subscription provider. Using the IBM Telco Customer Churn dataset (7,043 customer records), the system formulates churn prediction as a binary classification problem ($y \in \{0, 1\}$). To counteract severe class imbalance (73.46% retained vs. 26.54% churned), the project implements cost-sensitive **Balanced Logistic Regression** within a strictly leak-free Scikit-Learn pipeline. 

On the held-out test set (1,409 unseen customers), the selected model achieves an **ROC-AUC of 0.8417**, a **PR-AUC of 0.6331**, an **Accuracy of 76.44%**, a **Recall of 73.26%**, a **Precision of 54.15%**, and an **F1-Score of 0.6227** at a decision threshold of $\tau = 0.57$ (tuned strictly on training validation folds). The system is deployed via an interactive Streamlit web dashboard featuring cross-field input validation, real-time probability estimation, application risk tiers, and model log-odds explanations.

---

## 1. Problem Statement & Business Motivation

In recurring revenue industries (telecommunications, digital streaming, SaaS), **customer retention** is economically vital. Customer acquisition costs (marketing, sales commissions, onboarding hardware) regularly exceed retention expenses by several multiples. 

When a customer cancels their service ("churns"):
1. The company loses predictable future monthly cash flows.
2. The sunk acquisition cost is not fully amortized.
3. Competitors gain market share.

**Project Objectives**:
1. Clean and preprocess raw tabular customer records without data leakage.
2. Perform structured Exploratory Data Analysis (EDA) to identify historical patterns associated with churn.
3. Train an interpretable binary Logistic Regression classifier using leak-free 5-fold stratified cross-validation.
4. Address class imbalance through cost-sensitive balanced weighting rather than synthetic oversampling.
5. Select a decision threshold using training out-of-fold validation to balance Precision and Recall.
6. Evaluate the finalized model on an untouched test split using standard classification metrics.
7. Deploy the end-to-end pipeline into an interactive Streamlit web application.

---

## 2. Dataset Description & Data Cleaning

### 2.1 Dataset Profile
The system utilizes the standard **IBM Telco Customer Churn dataset**:
- **Total Samples**: 7,043 customers
- **Total Attributes**: 21 raw columns (1 customer identifier, 19 input features, 1 target label)
- **Target Variable (`Churn`)**:
  - `No` (Retained): 5,174 customers (**73.46%**)
  - `Yes` (Churned): 1,869 customers (**26.54%**)
  - **Class Imbalance Ratio**: Approximately 2.77 to 1 (or 73.5% : 26.5%)

### 2.2 Data Cleaning & Integrity Decisions (`src/data_loader.py`)
1. **Handling Blank `TotalCharges` Values**:
   - In the raw CSV, 11 customer records had empty whitespace strings (`" "`) in the `TotalCharges` column, causing Pandas to import the entire feature as an `object` (text) dtype.
   - Programmatic verification revealed that all 11 customers had `tenure == 0`.
   - *Domain Rationale*: These are newly acquired customers who joined during the active billing cycle and have not yet received their first bill.
   - *Action*: Imputed `0.0` for these 11 records and cast the column to `float64`. This preserved 11 valid records without discarding data.
2. **Exclusion of `customerID`**:
   - The raw `customerID` column (e.g. `7590-VHVEG`) is an arbitrary database identifier. It carries zero predictive generalization and was removed to prevent spurious memorization.
3. **Standardizing `SeniorCitizen`**:
   - The raw data coded `SeniorCitizen` as integer `{0, 1}` while all other binary demographic columns used `{'No', 'Yes'}`.
   - It was mapped to `{'No', 'Yes'}` for schema consistency and clear Streamlit UI rendering.
4. **Data Immutability**:
   - Raw data in [`data/raw/Telco-Customer-Churn.csv`](file:///e:/SEM%203%20project/data/raw/Telco-Customer-Churn.csv) was maintained completely untouched (7,044 lines with header).

---

## 3. Preprocessing Architecture & Leakage Prevention

### 3.1 Feature Categorization
Features were programmatically partitioned into:
- **3 Numerical Features**: `tenure`, `MonthlyCharges`, `TotalCharges`.
- **16 Categorical Features**: `gender`, `SeniorCitizen`, `Partner`, `Dependents`, `PhoneService`, `MultipleLines`, `InternetService`, `OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport`, `StreamingTV`, `StreamingMovies`, `Contract`, `PaperlessBilling`, `PaymentMethod`.

### 3.2 Transformer Pipeline (`src/preprocessor.py`)
Constructed using Scikit-Learn's `ColumnTransformer`:
1. **Numerical Transformer**: `StandardScaler()`
   - Standardizes each numeric feature: $z = \frac{x - \mu}{\sigma}$.
   - Crucial for Logistic Regression because gradient updates and $L_2$ regularization penalties depend directly on feature magnitude.
2. **Categorical Transformer**: `OneHotEncoder(drop='first', handle_unknown='ignore', sparse_output=False)`
   - Dropping the first category (`drop='first'`) prevents exact multicollinearity (the dummy variable trap).
   - Generates 27 dummy columns from 16 categorical features.
   - Total transformed feature dimensions: $3 + 27 = \mathbf{30\text{ features}}$.
   - `handle_unknown='ignore'` guarantees production safety: if an unrecognized category appears at inference time, all dummy columns for that feature evaluate to 0 (assigning it to the reference baseline) without throwing exceptions.

### 3.3 Partitioning & Leakage Prevention
- **Split Ratio**: 80% Training (5,634 samples), 20% Testing (1,409 samples).
- **Stratification**: Stratified on `y` (`Churn`) to preserve identical class proportions (73.46% / 26.54%) across both subsets.
- **Random Seed**: `random_state=42` throughout.
- **Leakage Prevention**: Preprocessing transformers were **fitted strictly on the training partition (`X_train`)** and only applied to `X_test` via `.transform()`.

---

## 4. Mathematical Formulation of the Model

### 4.1 Logistic Regression Model
Logistic Regression models the posterior probability of the positive class ($y = 1$) via a linear combination of inputs passed through the logistic sigmoid link function:

$$z = w^T x + b = \sum_{i=1}^{m} w_i x_i + b$$

$$\hat{p} = P(y = 1 \mid x) = \sigma(z) = \frac{1}{1 + e^{-z}}$$

Where:
- $x \in \mathbb{R}^{30}$ is the preprocessed feature vector.
- $w \in \mathbb{R}^{30}$ is the learned weight vector.
- $b \in \mathbb{R}$ is the intercept (bias term).

### 4.2 Log-Odds & Odds Ratios
Taking the natural logarithm of the odds yields the linear predictor:

$$\ln\left(\frac{\hat{p}}{1 - \hat{p}}\right) = w_1 x_1 + w_2 x_2 + \dots + w_m x_m + b$$

The **Odds Ratio (OR)** associated with feature $x_i$ is given by exponentiating the coefficient:

$$\text{Odds Ratio} = e^{w_i}$$

- **Categorical Features (with `drop='first'`)**: $e^{w_i}$ represents the multiplicative change in the odds of churn when feature $x_i = 1$ compared to the omitted **reference category**.
- **Standardized Numerical Features**: $e^{w_i}$ represents the multiplicative change in the odds of churn per **one-standard-deviation increase** ($\Delta z = +1$), not a 1-unit raw change.

### 4.3 Objective Function & Class Balancing
The model minimizes the $L_2$-regularized weighted binary cross-entropy loss:

$$\mathcal{L}(w, b) = -\frac{1}{N} \sum_{j=1}^{N} c_{y_j} \left[ y_j \ln(\hat{p}_j) + (1 - y_j) \ln(1 - \hat{p}_j) \right] + \frac{1}{2C} \|w\|_2^2$$

To counteract class imbalance, `class_weight='balanced'` assigns sample weights inversely proportional to class frequencies:

$$c_k = \frac{N}{2 \times N_k}$$

For our training data ($N = 5,634$):
- $c_0 = \frac{5634}{2 \times 4139} \approx \mathbf{0.6806}$ (down-weights the majority retained class)
- $c_1 = \frac{5634}{2 \times 1495} \approx \mathbf{1.8843}$ (up-weights the minority churned class)

This penalizes False Negatives approximately $2.77\times$ more heavily than False Positives during gradient updates, shifting the decision surface to catch churners.

---

## 5. Model Training & Cross-Validation Results

### 5.1 Leak-Free 5-Fold Stratified Cross-Validation (`src/train.py`)
To ensure zero leakage across folds, cross-validation was executed on raw training features (`X_train_raw.csv`) using an initially unfitted Scikit-Learn `Pipeline`. In each fold, preprocessing was fitted strictly on the 4/5 training portion.

| Model Candidate | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Dummy (Majority Baseline)** | 0.7346 $\pm$ 0.0001 | 0.0000 $\pm$ 0.0000 | **0.0000 $\pm$ 0.0000** | 0.0000 $\pm$ 0.0000 | 0.5000 $\pm$ 0.0000 |
| **Logistic Regression (`class_weight=None`)** | 0.8028 $\pm$ 0.0123 | 0.6546 $\pm$ 0.0276 | 0.5445 $\pm$ 0.0407 | 0.5938 $\pm$ 0.0303 | 0.8462 $\pm$ 0.0126 |
| **Logistic Regression (`class_weight='balanced'`)** | 0.7497 $\pm$ 0.0146 | 0.5185 $\pm$ 0.0181 | **0.8020 $\pm$ 0.0379** | **0.6296 $\pm$ 0.0226** | 0.8459 $\pm$ 0.0124 |

### 5.2 Model Selection Rationale
- The unweighted model misses **45.55%** of churners on average (Recall = 54.45%).
- The balanced model detects **80.20%** of churners, with a superior F1-score (**0.6296 vs. 0.5938**) and identical discriminative capacity (ROC-AUC ~0.846).
- *Selection*: `LogisticRegression(class_weight='balanced', max_iter=1000, random_state=42)` was selected as the production model.

### 5.3 Out-of-Fold Threshold Selection
- Generated out-of-fold cross-validated probabilities across training samples via `cross_val_predict()`.
- Evaluated classification thresholds $\tau \in [0.10, 0.90]$.
- **Selected Threshold**: **$\tau = 0.57$**, which maximizes validation F1-score (**0.6367**, compared to 0.6133 at $\tau = 0.50$) by trimming false alarms while maintaining high recall.
- Persisted to [`models/model_config.json`](file:///e:/SEM%203%20project/models/model_config.json).

---

## 6. Held-Out Test Set Evaluation

The finalized deployment pipeline ([`models/churn_pipeline.joblib`](file:///e:/SEM%203%20project/models/churn_pipeline.joblib)) was evaluated once on the untouched test split (1,409 customers):

### 6.1 Performance Comparison Table
| Metric | Selected Threshold ($\tau = 0.57$) | Default Threshold ($\tau = 0.50$) | Analysis |
| :--- | :---: | :---: | :--- |
| **Accuracy** | **76.44%** | 73.81% | +2.63% overall improvement |
| **Precision** | **54.15%** | 50.43% | +3.72% fewer false alarms |
| **Recall (Sensitivity)** | **73.26%** | 78.34% | Catches nearly 3 out of 4 actual churners |
| **F1-Score** | **0.6227** | 0.6136 | Highest balanced harmonic mean |
| **ROC-AUC** | **0.8417** | 0.8417 | Excellent ranking power |
| **PR-AUC** | **0.6331** | 0.6331 | Significantly exceeds 26.54% random baseline |

### 6.2 Confusion Matrix Breakdown ($\tau = 0.57$)
```text
                     Predicted Retained (0)    Predicted Churn (1)
True Retained (0)             803 (TN)                 232 (FP)
True Churned  (1)             100 (FN)                 274 (TP)
```
- **True Negatives**: 803 (56.99%) retained customers correctly identified.
- **False Positives**: 232 (16.47%) non-churners flagged for retention attention.
- **False Negatives**: 100 (7.10%) missed churners.
- **True Positives**: 274 (19.45%) churners successfully caught.

---

## 7. Model Interpretation & Statistical Insights

Learned model intercept: **$b = -0.7068$**.

### 7.1 Key Churn Associations (Positive Weights)
1. **`InternetService = Fiber optic`** ($w = +0.8643$, $\text{OR} = 2.37$, Ref: `DSL`):
   Subscribers with Fiber Optic exhibit **$2.37\times$ higher odds of churn** relative to DSL subscribers.
   *Hypothesis*: Fiber Optic plans carry the highest monthly costs ($70–$100+), magnifying price sensitivity if service expectations are unmet.
2. **`Contract = Month-to-month`** (Reference baseline):
   Customers on month-to-month terms have significantly higher churn odds than contract holders.
3. **`PaymentMethod = Electronic check`** ($w = +0.3341$, $\text{OR} = 1.40$, Ref: `Bank transfer (automatic)`):
   Associated with **40% higher odds of churn** compared to automated bank transfer.
4. **`TotalCharges`** ($w = +0.4287$, $\text{OR} = 1.54$, $\sigma = \$2,266.77$):
   For every 1 standard deviation increase in cumulative charges (~$2,267), churn odds increase by 54% when controlling for tenure.

### 7.2 Key Retention Associations (Negative Weights)
1. **`tenure`** ($w = -1.2721$, $\text{OR} = 0.28$, $\sigma = 24.13\text{ months}$):
   For every 1 standard deviation increase in tenure (~24.1 months), the odds of churn decrease by **72%** ($\text{OR} = 0.28$).
2. **`Contract = Two year`** ($w = -1.3789$, $\text{OR} = 0.25$, Ref: `Month-to-month`):
   Two-year contract holders have **75% lower odds of churn** relative to month-to-month subscribers.
3. **`Contract = One year`** ($w = -0.6625$, $\text{OR} = 0.52$, Ref: `Month-to-month`):
   One-year contract holders have **48% lower odds of churn** relative to month-to-month subscribers.

---

## 8. Streamlit Web Application Architecture

Deployed in [`app/app.py`](file:///e:/SEM%203%20project/app/app.py):
- **Model Ingestion**: Loads [`models/churn_pipeline.joblib`](file:///e:/SEM%203%20project/models/churn_pipeline.joblib) and [`models/model_config.json`](file:///e:/SEM%203%20project/models/model_config.json) with `@st.cache_resource`.
- **Validation Engine**: Blocks inconsistent inputs (e.g. InternetService='No' with internet add-ons active; PhoneService='No' with MultipleLines active; tenure=0 with TotalCharges>0).
- **Inference**: Passes raw DataFrame into `pipeline.predict_proba()` without manual transformations.
- **Output Presentation**:
  - Binary decision: `Class 1 (Predicted Churn Risk)` vs. `Class 0 (Predicted Retained)` based on $\tau = 0.57$.
  - Continuous probability percentage score.
  - Application-defined risk tiers (`Low`, `Moderate`, `High`).
  - Additive feature contributions to model log-odds ($w_i \cdot x_i$), explicitly noting intercept exclusion and the non-linearity of probability conversion.

---

## 9. Limitations & Future Research

1. **Linear Decision Surface**: Logistic Regression models a linear combination of features. It cannot capture complex high-order interactions (e.g., tenure $\times$ monthly charges) without manual feature engineering.
2. **Absence of Empirical Probability Calibration**: Formal calibration diagnostics (Brier score, reliability diagrams, Platt scaling) were not independently conducted; probabilities reflect relative model-estimated likelihood scores.
3. **Cross-Sectional Observational Data**: The dataset represents a static snapshot. Longitudinal event-stream data tracking customer usage trends over time would provide richer temporal dynamics.
4. **Hypothetical Cost Assumption**: The 5–10x false-negative cost ratio is an illustrative business assumption. Production systems should derive thresholds from rigorous cost-utility matrices tied to actual retention campaign budgets.

---

## 10. Conclusion

The Customer Churn Prediction System demonstrates an academically sound, methodologically leak-free machine learning implementation. By appropriately addressing class imbalance, standardizing numerical features, encoding categories with reference baselines, tuning decision thresholds strictly on training folds, and deploying an interactive dashboard with rigorous validation, the project delivers an end-to-end data science artifact suitable for academic evaluation and viva defense.

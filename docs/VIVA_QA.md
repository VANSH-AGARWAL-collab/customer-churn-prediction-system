# Comprehensive Viva Defense Q&A Guide: Customer Churn Prediction System

This guide is designed to prepare you for your project viva voce and technical defense. Questions progress logically from foundational Python and machine learning basics to advanced methodological nuances, mathematical derivations, and architectural choices.

---

## Table of Contents
1. [Foundational Python & Data Science Concepts](#1-foundational-python--data-science-concepts)
2. [Dataset, Cleaning & Domain Specifics](#2-dataset-cleaning--domain-specifics)
3. [Feature Engineering, Scaling & Encoding](#3-feature-engineering-scaling--encoding)
4. [Logistic Regression Theory & Mathematical Formulation](#4-logistic-regression-theory--mathematical-formulation)
5. [Class Imbalance & Evaluation Metrics Strategy](#5-class-imbalance--evaluation-metrics-strategy)
6. [Data Leakage, Cross-Validation & Threshold Tuning](#6-data-leakage-cross-validation--threshold-tuning)
7. [Model Interpretation, Odds Ratios & Causality](#7-model-interpretation-odds-ratios--causality)
8. [Streamlit Deployment & Pipeline Integration](#8-streamlit-deployment--pipeline-integration)
9. [Limitations, Honest Nuances & Future Improvements](#9-limitations-honest-nuances--future-improvements)

---

## 1. Foundational Python & Data Science Concepts

### Q1.1: What is the core objective of this project?
**Answer**:  
The objective is to predict whether a telecommunications customer is at risk of terminating their subscription (churning) based on their account attributes, demographics, contracted services, and billing records. The primary goal is to provide customer success teams with early probability estimates to inform proactive retention initiatives.

### Q1.2: Why did you choose Python for this project?
**Answer**:  
Python is the de facto industry and academic standard for machine learning due to its mature ecosystem:
- **Pandas**: Tabular data ingestion, indexing, and cleaning.
- **NumPy**: Optimized vectorized array computations.
- **Scikit-Learn**: Robust implementation of transformers, estimators, cross-validation, and metrics.
- **Streamlit**: Rapid development of reactive, production-grade web dashboards in pure Python.

### Q1.3: What is the difference between supervised and unsupervised learning, and which one is used here?
**Answer**:  
- **Supervised Learning**: The algorithm learns a mapping function from input features ($X$) to known ground-truth labels ($y$).
- **Unsupervised Learning**: The algorithm uncovers latent patterns or clusters in unlabeled data without target guidance.
- **Our Project**: Uses **supervised binary classification** because each historical customer record is paired with a known ground-truth label: `Churn` (`'Yes'` or `'No'`).

---

## 2. Dataset, Cleaning & Domain Specifics

### Q2.1: Which dataset did you use, and what are its key properties?
**Answer**:  
We used the **IBM Telco Customer Churn benchmark dataset**:
- **7,043 customer records** and **21 raw columns**.
- Target feature: `Churn` (5,174 `No` [73.46%], 1,869 `Yes` [26.54%]).
- 1 non-predictive identifier: `customerID`.
- 19 predictive attributes covering demographics (gender, senior citizen, partner, dependents), account status (tenure, contract, payment method, paperless billing), subscribed services (phone, internet, add-ons), and financials (monthly charges, total charges).

### Q2.2: What data quality anomaly did you encounter in `TotalCharges`, and how did you resolve it?
**Answer**:  
In the raw CSV file, 11 customer records had empty whitespace strings (`" "`) in `TotalCharges`. This caused Pandas to infer the column as text (`object` dtype) instead of numeric (`float64`).
- **Investigation**: We programmatically verified that all 11 records had `tenure == 0`.
- **Domain Rationale**: These are brand-new customers who joined during the current billing cycle and had not yet been billed.
- **Solution**: We imputed `0.0` for these 11 rows and cast the column to `float64`. This preserved 11 legitimate customer samples instead of discarding them.

### Q2.3: Why did you drop `customerID`?
**Answer**:  
`customerID` is an arbitrary string identifier (e.g. `7590-VHVEG`). It has zero generalizable predictive relationship with churn. Retaining arbitrary identifiers can cause the model to memorize specific keys (overfitting) or add useless noise to gradient updates.

### Q2.4: Why did you map `SeniorCitizen` from `{0, 1}` to `{'No', 'Yes'}`?
**Answer**:  
In the raw data, `SeniorCitizen` was coded as integer 0/1, while all other demographic indicators (`Partner`, `Dependents`) used text strings `'No'` and `'Yes'`. Standardizing it ensures consistent categorical treatment in our preprocessing pipeline and user-friendly dropdowns in the Streamlit interface.

---

## 3. Feature Engineering, Scaling & Encoding

### Q3.1: Why is feature scaling mandatory for Logistic Regression?
**Answer**:  
Logistic Regression computes the linear combination $z = w^T x + b$ and optimizes weights via gradient descent while applying $L_2$ regularization penalties ($\frac{1}{2C} \|w\|_2^2$).
- If features are unscaled, `TotalCharges` (ranging up to \$8,684) would have vastly smaller weight updates than `tenure` (ranging from 0 to 72 months).
- Furthermore, regularization penalizes larger weight magnitudes equally, unfairly shrinking weights of small-scale features.
- We used `StandardScaler` to transform numerical features to mean $\mu = 0$ and standard deviation $\sigma = 1$:
  $$z = \frac{x - \mu}{\sigma}$$

### Q3.2: Why did you use `OneHotEncoder(drop='first')` instead of `drop=None`?
**Answer**:  
When categorical variables are encoded without dropping a category (`drop=None`), a category with $K$ levels creates $K$ dummy variables whose sum equals 1, creating **perfect multicollinearity** (the **dummy variable trap**).
- By specifying `drop='first'`, $K - 1$ binary indicator columns are created.
- The omitted category serves as the explicit **reference baseline**.
- This reduces the transformed feature space from 46 to **30 features**, stabilizes coefficient estimation, and makes odds ratios ($e^w$) mathematically interpretable relative to that reference category.

### Q3.3: What does `handle_unknown='ignore'` do in `OneHotEncoder`?
**Answer**:  
In production, if a new or unseen category is passed into the pipeline (for instance, through an unexpected API input), `handle_unknown='ignore'` prevents the application from crashing with an exception. Instead, it sets all dummy columns for that categorical feature to zero, effectively treating the input as the reference baseline.

### Q3.4: What is `ColumnTransformer` and why did you use it?
**Answer**:  
`ColumnTransformer` allows different preprocessing transformers to be applied to distinct subsets of columns (e.g. `StandardScaler` on numerical columns, `OneHotEncoder` on categorical columns) in a single unified Scikit-Learn object. This guarantees that all transformations are applied consistently and prevents training-serving skew.

---

## 4. Logistic Regression Theory & Mathematical Formulation

### Q4.1: Explain the mathematical formulation of Logistic Regression.
**Answer**:  
Logistic Regression models the probability of the positive class ($y = 1$) by computing a linear combination of inputs and passing it through the non-linear logistic sigmoid function:

$$z = \sum_{i=1}^{m} w_i x_i + b$$

$$P(y = 1 \mid x) = \sigma(z) = \frac{1}{1 + e^{-z}}$$

- When $z \to +\infty$, $\sigma(z) \to 1$.
- When $z \to -\infty$, $\sigma(z) \to 0$.
- When $z = 0$, $\sigma(z) = 0.5$.

### Q4.2: What is the log-odds (logit) function?
**Answer**:  
The log-odds is the natural logarithm of the ratio of the probability of churning to the probability of retaining:

$$\text{Odds} = \frac{p}{1 - p}$$

$$\text{Logit}(p) = \ln\left(\frac{p}{1 - p}\right) = z = w^T x + b$$

Logistic Regression is linear in the log-odds space, but non-linear in the probability space.

### Q4.3: What loss function does Logistic Regression optimize?
**Answer**:  
It optimizes the **Binary Cross-Entropy Loss** (also known as Log-Loss) via maximum likelihood estimation:

$$\mathcal{L}(w, b) = -\frac{1}{N} \sum_{j=1}^{N} \left[ y_j \ln(\hat{p}_j) + (1 - y_j) \ln(1 - \hat{p}_j) \right] + \frac{\lambda}{2} \|w\|_2^2$$

Linear Regression's Mean Squared Error (MSE) is not used because squaring the sigmoid output produces a non-convex loss surface with multiple local minima. Binary cross-entropy guarantees convexity.

---

## 5. Class Imbalance & Evaluation Metrics Strategy

### Q5.1: Why is Accuracy a misleading metric in Customer Churn prediction?
**Answer**:  
Because the Telco dataset has a ~3:1 class imbalance: 73.46% of customers do not churn.
- A trivial `DummyClassifier` that blindly predicts "No Churn" for 100% of customers achieves an apparent **73.46% accuracy**.
- However, its **Recall is 0.0%**—it completely misses all 1,869 churners.
- Relying on accuracy would give false confidence while offering zero business utility.

### Q5.2: Define Precision, Recall, and F1-score in the context of churn.
**Answer**:  
- **Precision**: $\frac{\text{TP}}{\text{TP} + \text{FP}}$  
  Out of all customers the model flagged as churn risks, what proportion actually churned? High precision minimizes false alarms and unnecessary retention spending.
- **Recall (Sensitivity)**: $\frac{\text{TP}}{\text{TP} + \text{FN}}$  
  Out of all customers who actually churned, what proportion did the model successfully intercept? High recall minimizes missed churners.
- **F1-Score**: $2 \times \frac{\text{Precision} \times \text{Recall}}{\text{Precision} + \text{Recall}}$  
  The harmonic mean of precision and recall, ensuring a balanced model that does not compromise one metric for the other.

### Q5.3: What is ROC-AUC, and what was your score?
**Answer**:  
**ROC-AUC** (Receiver Operating Characteristic - Area Under Curve) evaluates the model's ability to rank a randomly chosen positive sample higher than a randomly chosen negative sample across all possible classification thresholds.
- A random classifier scores 0.50.
- Our model achieved **0.8417** on the held-out test set, demonstrating strong discriminative ranking capability.

### Q5.4: What is PR-AUC, and why is it important for imbalanced data?
**Answer**:  
**PR-AUC** is the Area Under the Precision-Recall Curve.
- While the ROC curve can present an overly optimistic assessment under severe class imbalance because the False Positive Rate denominator (all negatives) is large, the PR curve focuses exclusively on the positive minority class.
- Our model achieved a **PR-AUC of 0.6331**, which significantly outperforms the random no-skill baseline of **0.2654** (the empirical churn prevalence).

### Q5.5: How did you handle class imbalance in model training?
**Answer**:  
We used cost-sensitive learning via `class_weight='balanced'` in Scikit-Learn.
- It computes sample weights inversely proportional to class frequencies:
  $$c_k = \frac{N}{2 \times N_k}$$
- In our training set, churners receive a weight of $\approx 1.88$ while retained customers receive a weight of $\approx 0.68$.
- This penalizes False Negatives approximately $2.77\times$ more heavily during loss minimization, raising cross-validation Recall from **54.45% to 80.20%**.

---

## 6. Data Leakage, Cross-Validation & Threshold Tuning

### Q6.1: What is data leakage, and how did you prevent it?
**Answer**:  
Data leakage occurs when information from outside the training dataset (such as the test split or validation folds) is inadvertently used during model fitting or feature transformation.
- **Test Set Isolation**: The test split was partitioned first and kept strictly untouched until final evaluation.
- **Cross-Validation Leakage Prevention**: We constructed an unfitted `Pipeline` bundling the `ColumnTransformer` with `LogisticRegression`. During 5-fold cross-validation, the scalers and encoders were **fitted strictly on the 4/5 training subset of each fold** and only transformed the 1/5 validation fold.

### Q6.2: What are Out-of-Fold (OOF) predictions, and why did you use them for threshold selection?
**Answer**:  
In 5-fold cross-validation, each sample resides in the validation fold exactly once. An **Out-of-Fold prediction** is the probability generated for a customer by a model that did not see that customer during training.
- By tuning the threshold across all OOF predictions, we optimized the threshold ($\tau = 0.57$) strictly on training data without touching the test set.
- Using the test set to tune thresholds would invalidate the test set as an unbiased benchmark.

### Q6.3: What was your selected threshold, and how did it perform on the test set?
**Answer**:  
The selected threshold was **$\tau = 0.57$** (maximizing training validation F1-score).
- On the held-out test set, $\tau = 0.57$ achieved **76.44% Accuracy**, **54.15% Precision**, **73.26% Recall**, and **0.6227 F1-score**.
- Compared to the default $\tau = 0.50$, the selected threshold reduced false alarms by 56 customers (from 288 down to 232) while preserving high recall (73.26%), resulting in a higher F1-score (0.6227 vs. 0.6136).

---

## 7. Model Interpretation, Odds Ratios & Causality

### Q7.1: How do you interpret the coefficient of a one-hot encoded categorical variable?
**Answer**:  
Because we used `drop='first'`, every categorical coefficient is interpreted strictly relative to its omitted reference category:
- **`Contract_Two year`** ($w = -1.3789$, $\text{OR} = e^{-1.3789} = 0.25$, Reference: `Month-to-month`):  
  A customer on a 2-year contract has **75% lower odds of churn** relative to an otherwise identical customer on a Month-to-month contract.
- **`InternetService_Fiber optic`** ($w = +0.8643$, $\text{OR} = 2.37$, Reference: `DSL`):  
  Having Fiber Optic more than doubles ($2.37\times$) the odds of churn relative to having DSL.

### Q7.2: How do you interpret the coefficient of a standardized numerical variable?
**Answer**:  
Because numerical features were standardized using `StandardScaler` ($z = \frac{x - \mu}{\sigma}$), the odds ratio $e^w$ applies to a **one-standard-deviation increase**, NOT a 1-unit raw change:
- **`tenure`** ($w = -1.2721$, $\text{OR} = 0.28$, $\sigma = 24.13\text{ months}$):  
  For every 1 standard deviation increase in tenure (~24.1 months), the odds of churn decrease by **72%** ($\text{OR} = 0.28$).

### Q7.3: Does a positive coefficient prove that a feature causes churn?
**Answer**:  
**No. Correlation does not imply causation.**
- Coefficients denote statistical associations observed in historical cohort data.
- For example, while Fiber Optic is associated with higher churn odds, this does not prove that Fiber Optic technology causes cancellation; rather, Fiber Optic plans carry higher monthly fee tiers ($70–$100+), which correlates with price sensitivity in observational data.

### Q7.4: What is the difference between a log-odds contribution and a probability percentage change?
**Answer**:  
The linear combination $\Delta z = w_i \cdot x_i$ represents an additive contribution to the **log-odds**. Because the logistic function $\sigma(z) = \frac{1}{1 + e^{-z}}$ is non-linear (S-shaped), an additive shift of $+0.5$ in log-odds does not correspond to a fixed percentage-point change in probability. Its impact depends on where the customer sits on the curve relative to the baseline intercept.

---

## 8. Streamlit Deployment & Pipeline Integration

### Q8.1: How does the Streamlit application perform predictions without retraining?
**Answer**:  
The application loads [`models/churn_pipeline.joblib`](file:///e:/SEM%203%20project/models/churn_pipeline.joblib) using Streamlit's `@st.cache_resource`.
- The pipeline encapsulates both the fitted `ColumnTransformer` (with `set_output(transform='pandas')`) and the fitted `LogisticRegression` estimator.
- When a user submits the web form, the raw customer dictionary is passed directly into `pipeline.predict_proba()`, executing the exact training-time transformations with zero manual scaling or encoding.

### Q8.2: What input validation checks did you implement in the application?
**Answer**:  
To prevent logically invalid inputs from entering the model:
1. **Internet Add-ons**: If `InternetService == 'No'`, all add-ons (`OnlineSecurity`, `TechSupport`, etc.) must be `'No internet service'`.
2. **Phone Service**: If `PhoneService == 'No'`, `MultipleLines` must be `'No phone service'`.
3. **Tenure & TotalCharges**: If `tenure == 0`, `TotalCharges` must be `0.0`. If `tenure > 0`, `TotalCharges` must be $> 0.0$.
4. **Financial Sanity**: `MonthlyCharges` and `TotalCharges` cannot be negative.

### Q8.3: How does the application distinguish the binary prediction from the risk tier?
**Answer**:  
- **Binary Decision**: Strictly determined by `is_churn = (probability >= 0.57)`, displaying `Class 1 (Predicted Churn Risk)` or `Class 0 (Predicted Retained)`.
- **Application Risk Tier**: Displays an operational label (`Low Risk` [$p < 35\%$], `Moderate Risk` [$35\% \le p < 57\%$], `High Risk` [$p \ge 57\%$]) to help business teams triage accounts, accompanied by a clear disclaimer that these tiers are application-defined categories.

---

## 9. Limitations, Honest Nuances & Future Improvements

### Q9.1: What are the primary technical limitations of your model?
**Answer**:  
1. **Linear Decision Boundary**: Logistic Regression models a linear hyperplane in log-odds space. It cannot capture non-linear feature interactions (such as tenure $\times$ monthly charges) unless explicitly engineered.
2. **Uncalibrated Probabilities**: While outputs are bounded in $[0, 1]$ by the sigmoid function, empirical probability calibration (Brier score, reliability diagrams) was not independently conducted.
3. **Cross-Sectional Dataset**: The data represents a single historical snapshot rather than a time-series tracking recurring customer behavior over time.

### Q9.2: What future improvements would you propose?
**Answer**:  
1. **Non-linear Models**: Benchmark non-linear algorithms such as Random Forests, XGBoost, or LightGBM while maintaining model interpretability via SHAP (SHapley Additive exPlanations).
2. **Empirical Probability Calibration**: Implement Platt scaling or isotonic regression to align predicted probabilities with actual empirical event frequencies.
3. **Dynamic Survival Analysis**: Implement survival models (e.g., Cox Proportional Hazards) to predict *when* a customer is expected to churn, rather than a binary classification.
4. **Business Cost Matrix Optimization**: Collaborate with finance teams to replace hypothetical cost ratios with empirical retention campaign expenses and customer lifetime values (LTV) to determine the exact profit-maximizing threshold.

"""
preprocessor.py
===============
Module for feature engineering, data transformation, and stratified train-test splitting.

Core Responsibilities:
1. Separate features (X) and target (y).
2. Encode binary target 'Churn' ('Yes'/'No' -> 1/0).
3. Programmatically detect numerical and categorical feature columns.
4. Build a ColumnTransformer pipeline:
   - StandardScaler for numerical columns.
   - OneHotEncoder(handle_unknown='ignore') for categorical columns.
5. Perform an 80:20 Stratified train-test split (random_state=42).
6. Fit the ColumnTransformer ONLY on training data (X_train) and transform both
   X_train and X_test to strictly prevent data leakage.
7. Save the processed datasets and the fitted preprocessor artifact.
"""

import os
import sys
from pathlib import Path
from typing import Tuple, List
import pandas as pd
import numpy as np
import joblib

# Ensure project root is in sys.path so src imports work in all execution contexts
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer

try:
    from src.data_loader import get_cleaned_data
except ModuleNotFoundError:
    from data_loader import get_cleaned_data


def separate_features_and_target(df: pd.DataFrame, target_col: str = "Churn") -> Tuple[pd.DataFrame, pd.Series]:
    """
    Separates the input DataFrame into feature matrix X and target vector y.
    Encodes binary target 'Churn' ('Yes' -> 1, 'No' -> 0).

    Why this is required:
    - Scikit-learn algorithms require the predictive features (X) and label (y)
      to be passed as distinct data structures.
    - Logistic regression computes probability of class 1 using the sigmoid function,
      so the target must be binary numeric (0 and 1).

    Parameters:
    -----------
    df : pd.DataFrame
        Cleaned dataframe.
    target_col : str
        Name of the target column ('Churn').

    Returns:
    --------
    Tuple[pd.DataFrame, pd.Series]
        Feature matrix X and encoded binary target vector y.
    """
    if target_col not in df.columns:
        raise KeyError(f"Target column '{target_col}' not found in dataframe.")

    X = df.drop(columns=[target_col]).copy()
    y = df[target_col].map({'No': 0, 'Yes': 1}).astype(int)

    return X, y


def identify_feature_types(X: pd.DataFrame) -> Tuple[List[str], List[str]]:
    """
    Programmatically detects numerical and categorical feature columns.

    Why programmatic detection is required:
    - Avoids hardcoded lists and makes code adaptable if additional features are added.
    - Numerical features (float64, int64) require scaling.
    - Categorical features (object, category) require one-hot encoding.

    Parameters:
    -----------
    X : pd.DataFrame
        Input feature matrix.

    Returns:
    --------
    Tuple[List[str], List[str]]
        List of numerical column names, list of categorical column names.
    """
    # Include 'object', 'category', 'string', 'str' for compatibility across pandas versions
    numerical_cols = X.select_dtypes(include=['int64', 'float64']).columns.tolist()
    categorical_cols = X.select_dtypes(include=['object', 'category', 'string', 'str']).columns.tolist()

    return numerical_cols, categorical_cols


def build_preprocessor(numerical_cols: List[str], categorical_cols: List[str]) -> ColumnTransformer:
    """
    Constructs a ColumnTransformer to apply StandardScaler to numerical features
    and OneHotEncoder to categorical features.

    Why each technique is required:
    1. StandardScaler:
       - Formula: z = (x - mean) / std.
       - Logistic regression uses gradient-based optimization and L1/L2 regularization.
       - Features with larger scales (e.g. TotalCharges up to $8000) would dominate
         gradient updates and be unfairly penalized by regularization compared to
         features with smaller scales (e.g. tenure up to 72 months).
    2. OneHotEncoder(handle_unknown='ignore'):
       - Machine learning models cannot directly process text strings ('DSL', 'Fiber optic').
       - One-hot encoding creates binary (0/1) indicator columns for each category.
       - 'handle_unknown="ignore"' guarantees that if an unseen category appears during
         inference in the Streamlit app, it safely encodes as all zeros rather than crashing.

    Parameters:
    -----------
    numerical_cols : List[str]
        List of continuous numeric columns.
    categorical_cols : List[str]
        List of categorical columns.

    Returns:
    --------
    ColumnTransformer
        Unfitted ColumnTransformer pipeline.
    """
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), numerical_cols),
            ('cat', OneHotEncoder(drop='first', handle_unknown='ignore', sparse_output=False), categorical_cols)
        ],
        remainder='drop'  # Drop any unexpected leftover columns
    )
    preprocessor.set_output(transform='pandas')
    return preprocessor


def preprocess_data(
    data_path: str = "data/raw/Telco-Customer-Churn.csv",
    test_size: float = 0.2,
    random_state: int = 42
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, ColumnTransformer]:
    """
    Executes the complete preprocessing pipeline:
    1. Loads cleaned data.
    2. Separates X and y.
    3. Programmatically detects feature types.
    4. Performs an 80:20 stratified train-test split.
    5. Fits ColumnTransformer ONLY on X_train.
    6. Transforms both X_train and X_test.
    7. Saves processed files and the fitted preprocessor artifact.

    Why Stratified Split is required:
    - The dataset has class imbalance (~73.5% No, ~26.5% Yes).
    - Stratified splitting guarantees that both train and test sets have the exact
      same proportion of churners, preventing evaluation bias.

    Why fitting only on X_train is required (Data Leakage Prevention):
    - Computing mean/std or category levels on the entire dataset before splitting
      leaks test set information into the training phase.
    - Fitting ONLY on X_train simulates real-world production where test data is unseen.

    Returns:
    --------
    Tuple:
        X_train_df, X_test_df, y_train, y_test, fitted_preprocessor
    """
    # Step 1: Load cleaned data
    df = get_cleaned_data(data_path)

    # Step 2: Separate features and target
    X, y = separate_features_and_target(df)

    # Step 3: Identify feature types
    numerical_cols, categorical_cols = identify_feature_types(X)
    print(f"[Preprocessor] Detected {len(numerical_cols)} numerical features: {numerical_cols}")
    print(f"[Preprocessor] Detected {len(categorical_cols)} categorical features: {categorical_cols}")

    # Step 4: Stratified Train-Test Split (80:20)
    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X, y,
        test_size=test_size,
        stratify=y,
        random_state=random_state
    )
    print(f"[Preprocessor] Train-Test split completed (80:20, stratified, random_state={random_state}).")

    # Step 5 & 6: Build and Fit Preprocessor ONLY on X_train
    preprocessor = build_preprocessor(numerical_cols, categorical_cols)
    
    # Fit and transform X_train
    X_train_transformed = preprocessor.fit_transform(X_train_raw)
    # Only transform X_test (NO fitting)
    X_test_transformed = preprocessor.transform(X_test_raw)

    # Extract transformed feature names
    feature_names = preprocessor.get_feature_names_out()

    # Convert arrays back to DataFrames for transparent inspection and CSV export
    X_train_df = pd.DataFrame(X_train_transformed, columns=feature_names, index=X_train_raw.index)
    X_test_df = pd.DataFrame(X_test_transformed, columns=feature_names, index=X_test_raw.index)

    # Step 7: Save raw splits, processed splits, and preprocessor artifact
    os.makedirs("data/processed", exist_ok=True)
    os.makedirs("models", exist_ok=True)

    # Save un-transformed raw splits for clean leak-free pipeline cross-validation
    X_train_raw.to_csv("data/processed/X_train_raw.csv", index=False)
    X_test_raw.to_csv("data/processed/X_test_raw.csv", index=False)

    # Save transformed splits for transparent inspection
    X_train_df.to_csv("data/processed/X_train.csv", index=False)
    X_test_df.to_csv("data/processed/X_test.csv", index=False)
    y_train.to_csv("data/processed/y_train.csv", index=False)
    y_test.to_csv("data/processed/y_test.csv", index=False)

    preprocessor_path = "models/preprocessor.joblib"
    joblib.dump(preprocessor, preprocessor_path)
    print(f"[Preprocessor] Saved fitted ColumnTransformer to '{preprocessor_path}'.")
    print("[Preprocessor] Saved raw and preprocessed splits to 'data/processed/'.")

    return X_train_raw, X_test_raw, X_train_df, X_test_df, y_train, y_test, preprocessor


if __name__ == "__main__":
    X_train_raw, X_test_raw, X_train, X_test, y_train, y_test, preprocessor = preprocess_data()
    print("\n=== PREPROCESSING COMPLETED SUCCESSFULLY ===")
    print(f"X_train_raw shape: {X_train_raw.shape}")
    print(f"X_test_raw shape:  {X_test_raw.shape}")
    print(f"X_train (encoded) shape: {X_train.shape}")
    print(f"X_test (encoded) shape:  {X_test.shape}")
    print(f"y_train shape: {y_train.shape}")
    print(f"y_test shape:  {y_test.shape}")
    print(f"\nTarget distribution in y_train:\n{y_train.value_counts(normalize=True).round(4) * 100}")
    print(f"\nTarget distribution in y_test:\n{y_test.value_counts(normalize=True).round(4) * 100}")
    print(f"\nTotal encoded features with drop='first': {X_train.shape[1]}")
    print(f"Sample encoded column names:\n{list(X_train.columns[:8])}")

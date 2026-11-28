"""
data_loader.py
==============
Module for loading, validating, and performing initial data cleaning on the
Telco Customer Churn dataset.

Key Operations:
1. Load raw data without mutating the original CSV.
2. Validate expected schema and column presence.
3. Check and report duplicate records.
4. Clean and convert 'TotalCharges' from object/string to float64:
   - Identifies the 11 blank records.
   - Verifies that tenure == 0 for all 11 records.
   - Sets their TotalCharges to 0.0 (since new customers have not been billed yet).
5. Standardize 'SeniorCitizen' from {0, 1} to {'No', 'Yes'} for consistency.
6. Drop the non-predictive 'customerID' identifier.
"""

import os
from typing import Tuple
import pandas as pd


# List of expected columns in the raw IBM Telco Customer Churn dataset
EXPECTED_COLUMNS = [
    'customerID', 'gender', 'SeniorCitizen', 'Partner', 'Dependents',
    'tenure', 'PhoneService', 'MultipleLines', 'InternetService',
    'OnlineSecurity', 'OnlineBackup', 'DeviceProtection', 'TechSupport',
    'StreamingTV', 'StreamingMovies', 'Contract', 'PaperlessBilling',
    'PaymentMethod', 'MonthlyCharges', 'TotalCharges', 'Churn'
]


def load_raw_data(filepath: str = "data/raw/Telco-Customer-Churn.csv") -> pd.DataFrame:
    """
    Loads raw CSV data from the specified filepath after validating existence and schema.

    Parameters:
    -----------
    filepath : str
        Path to the raw CSV file.

    Returns:
    --------
    pd.DataFrame
        The loaded raw DataFrame.
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(
            f"Dataset not found at '{filepath}'. Please ensure Phase 1 data download succeeded."
        )

    # Read dataset without altering the original file
    df = pd.read_csv(filepath)

    # Schema validation
    missing_cols = [col for col in EXPECTED_COLUMNS if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Schema mismatch: missing columns {missing_cols}")

    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Performs data cleaning:
    - Verifies and cleans the 11 blank TotalCharges records (where tenure == 0).
    - Converts TotalCharges to float64.
    - Maps SeniorCitizen (0/1) to ('No'/'Yes') for consistency with other demographic fields.
    - Drops customerID as it is a unique identifier with no predictive value.
    - Checks for duplicate rows.

    Parameters:
    -----------
    df : pd.DataFrame
        Raw input dataframe.

    Returns:
    --------
    pd.DataFrame
        Cleaned dataframe ready for exploratory analysis and preprocessing.
    """
    # Create a copy so we never mutate the original dataframe in memory
    cleaned_df = df.copy()

    # 1. Check for duplicates
    dup_count = cleaned_df.duplicated().sum()
    if dup_count > 0:
        cleaned_df = cleaned_df.drop_duplicates()
        print(f"[DataLoader] Removed {dup_count} duplicate row(s).")
    else:
        print("[DataLoader] Checked duplicates: 0 duplicates found.")

    # 2. Inspect blank TotalCharges values
    # In raw data, new customers with tenure == 0 have whitespace string " " in TotalCharges
    blank_mask = cleaned_df['TotalCharges'].astype(str).str.strip() == ''
    num_blanks = blank_mask.sum()

    if num_blanks > 0:
        # Verify that these blank records all correspond to tenure == 0
        tenure_of_blanks = cleaned_df.loc[blank_mask, 'tenure']
        all_zero_tenure = (tenure_of_blanks == 0).all()

        if all_zero_tenure:
            print(
                f"[DataLoader] Found {num_blanks} blank 'TotalCharges' records. "
                f"Verified all have tenure == 0. Imputing TotalCharges = 0.0."
            )
            # Impute 0.0 because customer has just joined and has not completed a billing cycle
            cleaned_df.loc[blank_mask, 'TotalCharges'] = "0.0"
        else:
            raise ValueError(
                "Unexpected blank TotalCharges records found with non-zero tenure!"
            )

    # Convert TotalCharges to float64
    cleaned_df['TotalCharges'] = pd.to_numeric(cleaned_df['TotalCharges'], errors='raise')

    # 3. Standardize SeniorCitizen from integer 0/1 to categorical 'No'/'Yes'
    # This aligns SeniorCitizen with Partner ('Yes'/'No') and Dependents ('Yes'/'No')
    cleaned_df['SeniorCitizen'] = cleaned_df['SeniorCitizen'].map({0: 'No', 1: 'Yes'})

    # 4. Drop customerID (identifiers carry no generalizable predictive pattern and cause overfitting)
    if 'customerID' in cleaned_df.columns:
        cleaned_df = cleaned_df.drop(columns=['customerID'])
        print("[DataLoader] Dropped 'customerID' feature (non-predictive identifier).")

    return cleaned_df


def get_cleaned_data(filepath: str = "data/raw/Telco-Customer-Churn.csv") -> pd.DataFrame:
    """
    Convenience function that loads and cleans the dataset in one step.
    """
    raw_df = load_raw_data(filepath)
    cleaned_df = clean_data(raw_df)
    return cleaned_df


if __name__ == "__main__":
    df = get_cleaned_data()
    print("\nCleaned Data Summary:")
    print(f"Shape: {df.shape}")
    print(f"TotalCharges dtype: {df['TotalCharges'].dtype}")
    print(f"SeniorCitizen values: {df['SeniorCitizen'].unique().tolist()}")
    print(f"Columns ({len(df.columns)}): {df.columns.tolist()}")

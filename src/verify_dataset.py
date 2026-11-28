import pandas as pd

def verify_raw_data():
    file_path = "data/raw/Telco-Customer-Churn.csv"
    df = pd.read_csv(file_path)
    
    print("=== DATASET SHAPE ===")
    print(f"Total Rows: {df.shape[0]}")
    print(f"Total Columns: {df.shape[1]}")
    
    print("\n=== COLUMN NAMES AND DATA TYPES ===")
    for col, dtype in df.dtypes.items():
        print(f" - {col:<20} : {dtype}")
        
    print("\n=== MISSING VALUES PER COLUMN ===")
    missing = df.isnull().sum()
    print(missing[missing > 0] if missing.sum() > 0 else "No explicit NaN values found (Note: blank strings need checking in Preprocessing).")

    print("\n=== TARGET VARIABLE ('Churn') DISTRIBUTION ===")
    counts = df['Churn'].value_counts()
    percentages = df['Churn'].value_counts(normalize=True) * 100
    for val in counts.index:
        print(f" - {val:<5}: {counts[val]:>5} ({percentages[val]:.2f}%)")

if __name__ == "__main__":
    verify_raw_data()

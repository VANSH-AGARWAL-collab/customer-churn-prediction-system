import os
import sys
from pathlib import Path

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Configure Matplotlib writable cache directory
os.environ['MPLCONFIGDIR'] = str(PROJECT_ROOT / '.matplotlib')

import matplotlib
matplotlib.use('Agg') # Non-interactive backend for generating images cleanly
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np

from src.data_loader import get_cleaned_data

# Create figures directory
FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

# Set Seaborn visual style
sns.set_theme(style="whitegrid", palette="muted")
plt.rcParams.update({'font.sans-serif': 'Arial', 'font.size': 11})

def run_eda():
    print("Loading cleaned dataset...")
    df = get_cleaned_data()
    print(f"Dataset loaded: {df.shape[0]} rows, {df.shape[1]} columns.\n")

    # Helper function for churn rate calculation
    def calc_churn_rate(column_name):
        ct = pd.crosstab(df[column_name], df['Churn'], margins=True)
        rates = pd.crosstab(df[column_name], df['Churn'], normalize='index') * 100
        result = pd.concat([ct['No'], ct['Yes'], ct['All'], rates['Yes']], axis=1)
        result.columns = ['Retained (No)', 'Churned (Yes)', 'Total', 'Churn Rate (%)']
        return result.round(2)

    # 1. Target Variable: Churn Distribution
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    churn_counts = df['Churn'].value_counts()
    churn_rates = df['Churn'].value_counts(normalize=True) * 100

    colors = ['#2b5c8f', '#d9534f']
    sns.barplot(x=churn_counts.index, y=churn_counts.values, hue=churn_counts.index, palette=colors, legend=False, ax=axes[0])
    axes[0].set_title("Customer Churn Count", fontsize=14, fontweight='bold')
    axes[0].set_xlabel("Churn Status")
    axes[0].set_ylabel("Number of Customers")
    for i, v in enumerate(churn_counts.values):
        axes[0].text(i, v + 50, f"{v:,} ({churn_rates.iloc[i]:.1f}%)", ha='center', fontweight='bold')

    axes[1].pie(churn_counts.values, labels=churn_counts.index, autopct='%1.1f%%',
               startangle=90, colors=colors, explode=(0, 0.08),
               wedgeprops={'edgecolor': 'white', 'linewidth': 2})
    axes[1].set_title("Churn Ratio (Proportion)", fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "01_churn_distribution.png", dpi=200)
    plt.close()
    print("1. Saved 01_churn_distribution.png")
    print(churn_rates)

    # 2. Gender vs Churn
    fig, ax = plt.subplots(figsize=(8, 5))
    gender_stats = calc_churn_rate('gender')
    print("\n2. Gender vs Churn:")
    print(gender_stats)
    
    sns.countplot(data=df, x='gender', hue='Churn', palette=colors, ax=ax)
    ax.set_title("Customer Churn by Gender", fontsize=14, fontweight='bold')
    ax.set_xlabel("Gender")
    ax.set_ylabel("Customer Count")
    ax.legend(title="Churn", labels=["Retained", "Churned"])
    # Annotate churn percentage
    for i, gender in enumerate(['Female', 'Male']):
        rate = gender_stats.loc[gender, 'Churn Rate (%)']
        ax.text(i, df[df['gender'] == gender].shape[0] / 2, f"Churn Rate:\n{rate:.1f}%",
                ha='center', va='center', bbox=dict(boxstyle='round', facecolor='white', alpha=0.8),
                fontweight='bold')
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "02_gender_vs_churn.png", dpi=200)
    plt.close()

    # 3. Contract Type vs Churn
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    contract_stats = calc_churn_rate('Contract')
    print("\n3. Contract vs Churn:")
    print(contract_stats)

    sns.countplot(data=df, x='Contract', hue='Churn', palette=colors, ax=axes[0])
    axes[0].set_title("Customer Volume by Contract Type", fontsize=13, fontweight='bold')
    axes[0].set_xlabel("Contract Type")
    axes[0].set_ylabel("Customer Count")
    axes[0].legend(title="Churn")

    contract_churn_pct = df.groupby('Contract')['Churn'].apply(lambda x: (x == 'Yes').mean() * 100).reset_index()
    sns.barplot(data=contract_churn_pct, x='Contract', y='Churn', hue='Contract', palette='Reds_r', legend=False, ax=axes[1])
    axes[1].set_title("Churn Rate (%) by Contract Type", fontsize=13, fontweight='bold')
    axes[1].set_xlabel("Contract Type")
    axes[1].set_ylabel("Churn Rate (%)")
    for i, v in enumerate(contract_churn_pct['Churn']):
        axes[1].text(i, v + 1, f"{v:.1f}%", ha='center', fontweight='bold')
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "03_contract_vs_churn.png", dpi=200)
    plt.close()

    # 4. Tenure vs Churn
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    sns.kdeplot(data=df, x='tenure', hue='Churn', common_norm=False, fill=True, palette=colors, ax=axes[0])
    axes[0].set_title("Tenure Density Distribution by Churn", fontsize=13, fontweight='bold')
    axes[0].set_xlabel("Tenure (Months)")
    axes[0].set_ylabel("Density")

    sns.boxplot(data=df, x='Churn', y='tenure', palette=colors, ax=axes[1])
    axes[1].set_title("Tenure Spread (Boxplot)", fontsize=13, fontweight='bold')
    axes[1].set_xlabel("Churn Status")
    axes[1].set_ylabel("Tenure (Months)")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "04_tenure_vs_churn.png", dpi=200)
    plt.close()
    print("\n4. Tenure median by Churn:")
    print(df.groupby('Churn')['tenure'].describe())

    # 5. Monthly Charges vs Churn
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    sns.kdeplot(data=df, x='MonthlyCharges', hue='Churn', common_norm=False, fill=True, palette=colors, ax=axes[0])
    axes[0].set_title("Monthly Charges Density by Churn", fontsize=13, fontweight='bold')
    axes[0].set_xlabel("Monthly Charges ($)")
    axes[0].set_ylabel("Density")

    sns.boxplot(data=df, x='Churn', y='MonthlyCharges', palette=colors, ax=axes[1])
    axes[1].set_title("Monthly Charges Distribution (Boxplot)", fontsize=13, fontweight='bold')
    axes[1].set_xlabel("Churn Status")
    axes[1].set_ylabel("Monthly Charges ($)")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "05_monthly_charges_vs_churn.png", dpi=200)
    plt.close()
    print("\n5. Monthly Charges median by Churn:")
    print(df.groupby('Churn')['MonthlyCharges'].describe())

    # 6. Internet Service vs Churn
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    internet_stats = calc_churn_rate('InternetService')
    print("\n6. Internet Service vs Churn:")
    print(internet_stats)

    sns.countplot(data=df, x='InternetService', hue='Churn', palette=colors, ax=axes[0])
    axes[0].set_title("Customer Count by Internet Service", fontsize=13, fontweight='bold')
    axes[0].set_xlabel("Internet Service Type")
    axes[0].set_ylabel("Number of Customers")
    axes[0].legend(title="Churn")

    internet_churn_pct = df.groupby('InternetService')['Churn'].apply(lambda x: (x == 'Yes').mean() * 100).reset_index()
    sns.barplot(data=internet_churn_pct, x='InternetService', y='Churn', hue='InternetService', palette='Oranges_r', legend=False, ax=axes[1])
    axes[1].set_title("Churn Rate (%) by Internet Service", fontsize=13, fontweight='bold')
    axes[1].set_xlabel("Internet Service Type")
    axes[1].set_ylabel("Churn Rate (%)")
    for i, v in enumerate(internet_churn_pct['Churn']):
        axes[1].text(i, v + 1, f"{v:.1f}%", ha='center', fontweight='bold')
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "06_internet_service_vs_churn.png", dpi=200)
    plt.close()

    # 7. Payment Method vs Churn
    fig, axes = plt.subplots(1, 2, figsize=(16, 5))
    payment_stats = calc_churn_rate('PaymentMethod')
    print("\n7. Payment Method vs Churn:")
    print(payment_stats)

    sns.countplot(data=df, y='PaymentMethod', hue='Churn', palette=colors, ax=axes[0])
    axes[0].set_title("Payment Method Volume by Churn", fontsize=13, fontweight='bold')
    axes[0].set_xlabel("Number of Customers")
    axes[0].set_ylabel("Payment Method")
    axes[0].legend(title="Churn")

    payment_churn_pct = df.groupby('PaymentMethod')['Churn'].apply(lambda x: (x == 'Yes').mean() * 100).reset_index()
    sns.barplot(data=payment_churn_pct, y='PaymentMethod', x='Churn', hue='PaymentMethod', palette='Purples_r', legend=False, ax=axes[1])
    axes[1].set_title("Churn Rate (%) by Payment Method", fontsize=13, fontweight='bold')
    axes[1].set_xlabel("Churn Rate (%)")
    axes[1].set_ylabel("")
    for i, v in enumerate(payment_churn_pct['Churn']):
        axes[1].text(v + 1, i, f"{v:.1f}%", va='center', fontweight='bold')
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "07_payment_method_vs_churn.png", dpi=200)
    plt.close()

    # 8. Correlation Heatmap for Numerical Features
    fig, ax = plt.subplots(figsize=(8, 6))
    num_df = df[['tenure', 'MonthlyCharges', 'TotalCharges']].copy()
    num_df['Churn_numeric'] = df['Churn'].map({'No': 0, 'Yes': 1})
    corr = num_df.corr()
    print("\n8. Numerical Correlations:")
    print(corr.round(3))

    sns.heatmap(corr, annot=True, cmap='coolwarm', fmt=".3f", linewidths=1, ax=ax, cbar_kws={'label': 'Pearson Correlation'})
    ax.set_title("Correlation Heatmap: Numerical Features & Churn", fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "08_numerical_correlation_heatmap.png", dpi=200)
    plt.close()

    # 9. Tenure vs TotalCharges Colored by Churn
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.scatterplot(
        data=df, x='tenure', y='TotalCharges', hue='Churn',
        palette=colors, alpha=0.5, s=25, ax=ax
    )
    ax.set_title("Tenure vs TotalCharges (Colored by Churn)", fontsize=14, fontweight='bold')
    ax.set_xlabel("Tenure (Months)")
    ax.set_ylabel("Total Charges ($)")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "09_tenure_charges_churn_relationship.png", dpi=200)
    plt.close()
    print("9. Saved 09_tenure_charges_churn_relationship.png")
    print("\nAll EDA plots successfully generated in reports/figures/!")

if __name__ == "__main__":
    run_eda()

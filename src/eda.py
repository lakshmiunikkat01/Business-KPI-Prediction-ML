import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import os

def run_eda():
    df = pd.read_csv("data/processed/cleaned_data.csv")

    os.makedirs("outputs", exist_ok=True)

    # Correlation heatmap
    plt.figure(figsize=(8, 6))
    sns.heatmap(df.corr(), cmap="coolwarm")
    plt.title("Feature Correlation")
    plt.tight_layout()
    plt.savefig("outputs/correlation_heatmap.png")
    plt.close()

    # KPI distribution
    if "Profit" in df.columns:
        target = "Profit"
    elif "Sales" in df.columns:
        target = "Sales"
    else:
        target = df.columns[-1]

    plt.figure(figsize=(6, 4))
    sns.histplot(df[target], kde=True)
    plt.title(f"{target} Distribution")
    plt.tight_layout()
    plt.savefig("outputs/kpi_distribution.png")
    plt.close()

    print(" EDA plots saved in outputs/ folder")

if __name__ == "__main__":
    run_eda()

"""Reproducible exploratory data analysis and plots."""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from src.config import RAW_DATA_PATH, REPORT_DIR, TARGET_COLUMN


def run_eda(input_path=RAW_DATA_PATH):
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(input_path)
    summary = {
        "rows": int(df.shape[0]),
        "columns_including_target": int(df.shape[1]),
        "missing_values": {k: int(v) for k, v in df.isna().sum().items()},
        "target_distribution": {str(k): int(v) for k, v in df[TARGET_COLUMN].value_counts().sort_index().items()},
        "descriptive_statistics": df.describe(include="all").fillna("").to_dict()
    }
    (REPORT_DIR / "eda_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    numeric = df.select_dtypes(include="number")
    numeric.hist(figsize=(13, 9), bins=20, edgecolor="black")
    plt.tight_layout()
    plt.savefig(REPORT_DIR / "feature_histograms.png", dpi=160)
    plt.close()

    plt.figure(figsize=(10, 8))
    sns.heatmap(numeric.corr(), cmap="coolwarm", center=0, annot=True, fmt=".2f")
    plt.title("Correlation heatmap")
    plt.tight_layout()
    plt.savefig(REPORT_DIR / "correlation_heatmap.png", dpi=160)
    plt.close()

    plt.figure(figsize=(5, 4))
    sns.countplot(data=df, x=TARGET_COLUMN)
    plt.title("Binary target distribution (0=no disease, 1=disease)")
    plt.tight_layout()
    plt.savefig(REPORT_DIR / "class_balance.png", dpi=160)
    plt.close()
    print(json.dumps({k:v for k,v in summary.items() if k != "descriptive_statistics"}, indent=2))
    return summary

if __name__ == "__main__":
    run_eda()

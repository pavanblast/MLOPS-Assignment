"""Download and validate the UCI Heart Disease data."""
from pathlib import Path

import pandas as pd
from ucimlrepo import fetch_ucirepo

from src.config import RAW_DATA_PATH


def download_dataset(output_path: Path = RAW_DATA_PATH) -> pd.DataFrame:
    """Fetch UCI dataset 45 and save the Cleveland processed records as CSV.

    UCI's target `num` is 0 for no disease and 1..4 for disease presence.
    This project converts it to a binary target: 0 vs >0.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    dataset = fetch_ucirepo(id=45)
    X = dataset.data.features.copy()
    y = dataset.data.targets.copy()

    # Use the standard 13-feature Heart Disease subset and target column.
    X.columns = [str(c).strip().lower() for c in X.columns]
    target_series = y.iloc[:, 0]
    frame = X.copy()
    frame["target"] = pd.to_numeric(target_series, errors="coerce").values
    frame = frame.dropna(subset=["target"])
    frame["target"] = (frame["target"].astype(int) > 0).astype(int)

    # UCI may encode missing numeric values as '?' in some mirrors.
    for col in frame.columns:
        if col != "target":
            frame[col] = pd.to_numeric(frame[col], errors="coerce")
    frame.to_csv(output_path, index=False)
    return frame

if __name__ == "__main__":
    df = download_dataset()
    print(f"Saved {len(df)} rows to {RAW_DATA_PATH}")
    print("Target counts:")
    print(df["target"].value_counts().sort_index())

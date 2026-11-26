"""Leakage-safe offline feature engineering for Sparkov transactions."""

from pathlib import Path

import numpy as np
import pandas as pd

REQUIRED_COLUMNS = [
    "trans_date_trans_time",
    "cc_num",
    "merchant",
    "category",
    "amt",
    "merch_lat",
    "merch_long",
    "unix_time",
    "is_fraud",
]


def load_sparkov_data(filepath: str | Path) -> pd.DataFrame:
    """Load and chronologically sort the required Sparkov transaction fields."""
    df = pd.read_csv(
        filepath,
        usecols=REQUIRED_COLUMNS,
        parse_dates=["trans_date_trans_time"],
    )
    df["cc_num"] = df["cc_num"].astype(str)
    return df.sort_values(
        ["trans_date_trans_time", "cc_num"], kind="mergesort"
    ).reset_index(drop=True)


def haversine_km(lat1, lon1, lat2, lon2) -> np.ndarray:
    """Return vectorized great-circle distance in kilometers."""
    earth_radius_km = 6371.0
    lat1_rad, lon1_rad, lat2_rad, lon2_rad = np.radians(
        [lat1, lon1, lat2, lon2]
    )
    delta_lat = lat2_rad - lat1_rad
    delta_lon = lon2_rad - lon1_rad
    a = (
        np.sin(delta_lat / 2.0) ** 2
        + np.cos(lat1_rad) * np.cos(lat2_rad) * np.sin(delta_lon / 2.0) ** 2
    )
    a = np.clip(a, 0.0, 1.0)
    return 2.0 * earth_radius_km * np.arcsin(np.sqrt(a))


def engineer_point_in_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add per-card features derived only from transactions at earlier times."""
    result = df.copy()
    result["trans_date_trans_time"] = pd.to_datetime(
        result["trans_date_trans_time"]
    )
    result = result.sort_values(
        ["trans_date_trans_time", "cc_num"], kind="mergesort"
    ).copy()

    grouped = result.groupby("cc_num", sort=False, group_keys=False)
    previous_lat = grouped["merch_lat"].shift(1)
    previous_lon = grouped["merch_long"].shift(1)
    previous_time = grouped["trans_date_trans_time"].shift(1)

    result["distance_from_last_tx_km"] = haversine_km(
        previous_lat,
        previous_lon,
        result["merch_lat"],
        result["merch_long"],
    )
    elapsed = (result["trans_date_trans_time"] - previous_time).dt.total_seconds()
    result["time_since_last_tx_sec"] = elapsed
    result["travel_speed_kmh"] = (
        result["distance_from_last_tx_km"] / elapsed.clip(lower=1.0) * 3600.0
    )

    for feature, window, value in [
        ("tx_count_10m", "10min", "trans_date_trans_time"),
        ("tx_count_1h", "1h", "trans_date_trans_time"),
        ("user_avg_amt_30d", "30D", "amt"),
    ]:
        result[feature] = np.nan

    # Rolling windows are computed per card on its datetime index. closed='left'
    # excludes the current row, including when timestamps are equal.
    for _, indices in result.groupby("cc_num", sort=False).groups.items():
        card = result.loc[indices].sort_values("trans_date_trans_time", kind="mergesort")
        times = pd.DatetimeIndex(card["trans_date_trans_time"])
        for feature, window in [("tx_count_10m", "10min"), ("tx_count_1h", "1h")]:
            values = pd.Series(1.0, index=times).rolling(window, closed="left").sum()
            result.loc[card.index, feature] = values.to_numpy()
        averages = pd.Series(card["amt"].to_numpy(), index=times).rolling(
            "30D", closed="left"
        ).mean()
        result.loc[card.index, "user_avg_amt_30d"] = averages.to_numpy()

    result[["tx_count_10m", "tx_count_1h"]] = result[
        ["tx_count_10m", "tx_count_1h"]
    ].fillna(0.0)
    result["amt_to_user_avg_30d"] = (
        result["amt"] / result["user_avg_amt_30d"]
    ).replace([np.inf, -np.inf], np.nan).fillna(1.0)

    hour = (
        result["trans_date_trans_time"].dt.hour
        + result["trans_date_trans_time"].dt.minute / 60.0
        + result["trans_date_trans_time"].dt.second / 3600.0
    )
    angle = 2.0 * np.pi * hour / 24.0
    result["hour_sin"] = np.sin(angle)
    result["hour_cos"] = np.cos(angle)
    result["is_night_tx"] = result["trans_date_trans_time"].dt.hour.between(0, 5)
    return result.reset_index(drop=True)


def chronological_split(
    df: pd.DataFrame, train_frac: float = 0.70, val_frac: float = 0.15
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split chronologically while keeping identical timestamps in one partition."""
    assert 0.0 < train_frac < 1.0
    assert 0.0 < val_frac < 1.0
    assert train_frac + val_frac < 1.0
    ordered = df.sort_values("trans_date_trans_time", kind="mergesort").copy()
    timestamps = pd.Index(ordered["trans_date_trans_time"].drop_duplicates())
    assert len(timestamps) >= 3, "At least three unique timestamps are required"
    train_end = max(1, int(len(timestamps) * train_frac))
    val_end = max(train_end + 1, int(len(timestamps) * (train_frac + val_frac)))
    val_end = min(val_end, len(timestamps) - 1)
    train_times = set(timestamps[:train_end])
    val_times = set(timestamps[train_end:val_end])
    test_times = set(timestamps[val_end:])
    train = ordered[ordered["trans_date_trans_time"].isin(train_times)].copy()
    val = ordered[ordered["trans_date_trans_time"].isin(val_times)].copy()
    test = ordered[ordered["trans_date_trans_time"].isin(test_times)].copy()
    train_set = set(train["trans_date_trans_time"])
    val_set = set(val["trans_date_trans_time"])
    test_set = set(test["trans_date_trans_time"])
    assert train_set.isdisjoint(val_set)
    assert train_set.isdisjoint(test_set)
    assert val_set.isdisjoint(test_set)
    assert not train.empty and not val.empty and not test.empty
    return train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True)


def main() -> None:
    """Run the offline feature pipeline and persist chronological parquet splits."""
    raw_path = Path("data/raw/fraudTrain.csv")
    output_dir = Path("data/processed")
    output_dir.mkdir(parents=True, exist_ok=True)
    features = engineer_point_in_time_features(load_sparkov_data(raw_path))
    splits = chronological_split(features)
    for name, split in zip(("train", "val", "test"), splits, strict=True):
        split.to_parquet(output_dir / f"{name}.parquet", index=False)
        print(f"{name}: shape={split.shape}, fraud_rate={split['is_fraud'].mean():.6f}")


if __name__ == "__main__":
    main()

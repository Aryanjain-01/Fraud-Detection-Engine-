import pandas as pd
from pandas.testing import assert_frame_equal

from src.features.offline_features import engineer_point_in_time_features


def _sample() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "trans_date_trans_time": pd.to_datetime(
                ["2024-01-01 12:00", "2024-01-01 12:03", "2024-01-01 12:06"]
            ),
            "cc_num": ["card-1"] * 3,
            "amt": [10.0, 20.0, 30.0],
            "merch_lat": [26.9124, 28.6139, 26.9124],
            "merch_long": [75.7873, 77.2090, 75.7873],
        }
    )


def test_no_future_leakage() -> None:
    sample = _sample()
    original = engineer_point_in_time_features(sample)
    mutated = sample.copy()
    mutated.loc[2, ["amt", "merch_lat", "merch_long"]] = [9999.0, -50.0, -120.0]
    recomputed = engineer_point_in_time_features(mutated)
    assert_frame_equal(original.iloc[:2], recomputed.iloc[:2])


def test_velocity_and_impossible_travel() -> None:
    features = engineer_point_in_time_features(_sample())
    assert features["tx_count_10m"].tolist() == [0.0, 1.0, 2.0]
    assert features.loc[1, "distance_from_last_tx_km"] > 200
    assert features.loc[1, "travel_speed_kmh"] > 900

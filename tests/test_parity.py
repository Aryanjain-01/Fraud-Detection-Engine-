import fakeredis
import pandas as pd
import pytest

from src.features.offline_features import engineer_point_in_time_features
from src.features.online_store import RedisFeatureStore


def test_offline_online_feature_parity() -> None:
    transactions = pd.DataFrame(
        {
            "trans_date_trans_time": pd.to_datetime(
                ["2024-01-01 12:00:00", "2024-01-01 12:03:00", "2024-01-01 12:06:00"],
                utc=True,
            ),
            "cc_num": ["123"] * 3,
            "transaction_id": ["tx-1", "tx-2", "tx-3"],
            "merchant": ["merchant"] * 3,
            "category": ["grocery"] * 3,
            "amt": [10.0, 20.0, 30.0],
            "merch_lat": [26.9124, 28.6139, 26.9124],
            "merch_long": [75.7873, 77.2090, 75.7873],
            "unix_time": [1704110400, 1704110580, 1704110760],
        }
    )
    offline = engineer_point_in_time_features(transactions)
    store = RedisFeatureStore(fakeredis.FakeRedis(decode_responses=True))
    online_rows = []
    for row in transactions.to_dict(orient="records"):
        online_rows.append(store.compute_and_update_features(row))

    for feature in (
        "tx_count_10m",
        "tx_count_1h",
        "amt_to_user_avg_30d",
        "distance_from_last_tx_km",
        "travel_speed_kmh",
    ):
        for index in (1, 2):
            assert online_rows[index][feature] == pytest.approx(offline.loc[index, feature])

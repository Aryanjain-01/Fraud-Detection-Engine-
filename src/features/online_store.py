"""Redis-backed point-in-time features for real-time transaction scoring."""

from datetime import datetime, timezone

import numpy as np

from src.features.offline_features import haversine_km

SECONDS_10M = 10 * 60
SECONDS_1H = 60 * 60
SECONDS_30D = 30 * 24 * 60 * 60
SECONDS_31D = 31 * 24 * 60 * 60


class RedisFeatureStore:
    """Compute prior-only features and persist transaction state in Redis."""

    def __init__(self, redis_client):
        self.redis = redis_client

    def compute_and_update_features(self, tx: dict) -> dict:
        """Compute features from prior state, then atomically append this tx."""
        card_key = f"card:{tx['cc_num']}"
        history_key = f"{card_key}:tx_history"
        last_tx_key = f"{card_key}:last_tx"
        now = int(tx["unix_time"])

        # Read before writing, matching the offline left-closed rolling windows.
        transactions_10m = self.redis.zrangebyscore(
            history_key, min=now - SECONDS_10M, max=now - 1
        )
        transactions_1h = self.redis.zrangebyscore(
            history_key, min=now - SECONDS_1H, max=now - 1
        )
        transactions_30d = self.redis.zrangebyscore(
            history_key, min=now - SECONDS_30D, max=now - 1
        )
        past_amounts = [float(item.rsplit(":", 1)[1]) for item in transactions_30d]
        user_avg_amt = (
            float(np.mean(past_amounts)) if past_amounts else float(tx["amt"])
        )

        previous = self.redis.hgetall(last_tx_key)
        if previous:
            distance = float(
                haversine_km(
                    float(previous["lat"]),
                    float(previous["lon"]),
                    float(tx["merch_lat"]),
                    float(tx["merch_long"]),
                )
            )
            elapsed = now - int(previous["unix_time"])
            travel_speed = distance / max(elapsed, 1) * 3600.0
        else:
            distance = float("nan")
            elapsed = -1
            travel_speed = float("nan")

        current_time = datetime.fromtimestamp(now, tz=timezone.utc)
        hour = current_time.hour + current_time.minute / 60.0 + current_time.second / 3600.0
        angle = 2.0 * np.pi * hour / 24.0
        features = {
            "amt": float(tx["amt"]),
            "category": tx["category"],
            "tx_count_10m": float(len(transactions_10m)),
            "tx_count_1h": float(len(transactions_1h)),
            "user_avg_amt_30d": user_avg_amt,
            "amt_to_user_avg_30d": (
                float(tx["amt"]) / user_avg_amt if user_avg_amt else 1.0
            ),
            "distance_from_last_tx_km": distance,
            "time_since_last_tx_sec": float(elapsed),
            "travel_speed_kmh": float(travel_speed),
            "hour_sin": float(np.sin(angle)),
            "hour_cos": float(np.cos(angle)),
            "is_night_tx": current_time.hour <= 5,
        }

        pipeline = self.redis.pipeline(transaction=True)
        pipeline.zadd(
            history_key,
            {f"{tx['transaction_id']}:{tx['amt']}": now},
        )
        pipeline.zremrangebyscore(
            history_key, min="-inf", max=f"({now - SECONDS_30D}"
        )
        pipeline.hset(
            last_tx_key,
            mapping={
                "lat": tx["merch_lat"],
                "lon": tx["merch_long"],
                "unix_time": now,
            },
        )
        pipeline.expire(history_key, SECONDS_31D)
        pipeline.expire(last_tx_key, SECONDS_31D)
        pipeline.execute()
        return features

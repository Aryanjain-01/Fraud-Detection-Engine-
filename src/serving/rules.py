"""Deterministic hard rules layered over probabilistic risk scores."""

BLACKLISTED_MERCHANTS = {"fraud_Kirlin and Sons", "fraud_Sporer-Keebler"}


def evaluate_hard_rules(tx: dict, features: dict) -> list[str]:
    """Return all hard rules triggered by a transaction and its features."""
    rules = []
    if tx["merchant"] in BLACKLISTED_MERCHANTS:
        rules.append("BLACKLISTED_MERCHANT")
    speed = features.get("travel_speed_kmh", float("nan"))
    if speed > 900.0:
        rules.append(f"IMPOSSIBLE_TRAVEL ({speed:.0f} km/h)")
    if tx["amt"] > 25000.0:
        rules.append(f"EXCEEDS_HARD_LIMIT (${tx['amt']:.2f})")
    return rules

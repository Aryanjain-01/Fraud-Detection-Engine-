"""Replay chronological holdout transactions through the scoring API."""

import argparse
import time
from collections import Counter
from pathlib import Path

import httpx
import pandas as pd

from src.serving.schemas import TransactionRequest


def row_to_payload(row, idx: int) -> TransactionRequest:
    """Convert one processed transaction row into a validated API request."""
    return TransactionRequest(
        transaction_id=f"sim_{idx}",
        cc_num=str(row["cc_num"]),
        merchant=str(row["merchant"]),
        category=str(row["category"]),
        amt=float(row["amt"]),
        merch_lat=float(row["merch_lat"]),
        merch_long=float(row["merch_long"]),
        unix_time=int(row["unix_time"]),
    )


def replay(
    limit: int = 200,
    delay: float = 0.05,
    url: str = "http://127.0.0.1:8000/score",
    data_path: str | Path = "data/processed/test.parquet",
) -> dict:
    """Send up to ``limit`` chronological rows and print replay summaries."""
    transactions = pd.read_parquet(data_path).sort_values(
        "trans_date_trans_time", kind="mergesort"
    )
    outcomes: Counter[str] = Counter()
    blocked_amount = 0.0
    latencies = []
    sent = 0
    with httpx.Client(timeout=30.0) as client:
        for idx, (_, row) in enumerate(transactions.head(limit).iterrows()):
            payload = row_to_payload(row, idx)
            response = client.post(url, json=payload.model_dump())
            response.raise_for_status()
            result = response.json()
            decision = result["decision"]
            outcomes[decision] += 1
            if decision == "BLOCK":
                blocked_amount += payload.amt
            latencies.append(float(result["latency_ms"]))
            sent += 1
            if sent % 25 == 0:
                print(
                    f"Sent {sent}: APPROVE={outcomes['APPROVE']}, "
                    f"STEP_UP_OTP={outcomes['STEP_UP_OTP']}, "
                    f"BLOCK={outcomes['BLOCK']}"
                )
            if delay > 0:
                time.sleep(delay)

    report = {
        "total_sent": sent,
        "APPROVE": outcomes["APPROVE"],
        "STEP_UP_OTP": outcomes["STEP_UP_OTP"],
        "BLOCK": outcomes["BLOCK"],
        "total_blocked_amount": blocked_amount,
        "average_latency_ms": sum(latencies) / len(latencies) if latencies else 0.0,
    }
    print(
        "Final report: "
        f"total={report['total_sent']}, APPROVE={report['APPROVE']}, "
        f"STEP_UP_OTP={report['STEP_UP_OTP']}, BLOCK={report['BLOCK']}, "
        f"blocked_amount=${report['total_blocked_amount']:.2f}, "
        f"average_latency_ms={report['average_latency_ms']:.2f}"
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=200)
    parser.add_argument("--delay", type=float, default=0.05)
    parser.add_argument("--url", default="http://127.0.0.1:8000/score")
    args = parser.parse_args()
    replay(limit=args.limit, delay=args.delay, url=args.url)


if __name__ == "__main__":
    main()

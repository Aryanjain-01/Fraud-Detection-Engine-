"""Concurrent async load benchmark for the fraud scoring API."""

import argparse
import asyncio
import time
from pathlib import Path

import httpx
import numpy as np
import pandas as pd

from src.simulator.stream_replay import row_to_payload


def percentile(values: list[float], quantile: float) -> float:
    """Return a percentile in milliseconds, or zero for an empty sample."""
    return float(np.percentile(values, quantile)) if values else 0.0


async def run_benchmark(
    requests: int = 500,
    concurrency: int = 20,
    url: str = "http://127.0.0.1:8000/score",
    data_path: str | Path = "data/processed/test.parquet",
) -> dict:
    """Send concurrent requests and return client/server latency summaries."""
    if requests < 1 or concurrency < 1:
        raise ValueError("requests and concurrency must be positive")
    frame = pd.read_parquet(data_path)
    if frame.empty:
        raise ValueError("test parquet contains no transactions")
    rows = frame.sample(n=requests, replace=requests > len(frame), random_state=42)
    payloads = [
        row_to_payload(row, index).model_dump()
        for index, (_, row) in enumerate(rows.iterrows())
    ]

    semaphore = asyncio.Semaphore(concurrency)
    client_latencies = []
    server_latencies = []
    successful = 0
    started = time.perf_counter()
    limits = httpx.Limits(
        max_connections=concurrency, max_keepalive_connections=concurrency
    )

    async with httpx.AsyncClient(timeout=30.0, limits=limits) as client:
        async def send_one(payload: dict) -> None:
            nonlocal successful
            async with semaphore:
                request_started = time.perf_counter()
                try:
                    response = await client.post(url, json=payload)
                    if response.is_success:
                        result = response.json()
                        successful += 1
                        if "latency_ms" in result:
                            server_latencies.append(float(result["latency_ms"]))
                except (httpx.HTTPError, ValueError):
                    pass
                finally:
                    client_latencies.append(
                        (time.perf_counter() - request_started) * 1000.0
                    )

        await asyncio.gather(*(send_one(payload) for payload in payloads))

    duration = time.perf_counter() - started
    report = {
        "total_requests": requests,
        "success_rate_percent": successful / requests * 100.0,
        "throughput_requests_per_second": requests / duration if duration else 0.0,
        "client_latency_p50_ms": percentile(client_latencies, 50),
        "client_latency_p95_ms": percentile(client_latencies, 95),
        "client_latency_p99_ms": percentile(client_latencies, 99),
        "client_latency_max_ms": max(client_latencies, default=0.0),
        "server_latency_p50_ms": percentile(server_latencies, 50),
        "server_latency_p95_ms": percentile(server_latencies, 95),
        "server_latency_p99_ms": percentile(server_latencies, 99),
    }
    print(f"Total requests: {report['total_requests']}")
    print(f"Success rate: {report['success_rate_percent']:.2f}%")
    print(f"Throughput: {report['throughput_requests_per_second']:.2f} req/sec")
    print(
        "Client latency (ms): "
        f"p50={report['client_latency_p50_ms']:.2f}, "
        f"p95={report['client_latency_p95_ms']:.2f}, "
        f"p99={report['client_latency_p99_ms']:.2f}, "
        f"max={report['client_latency_max_ms']:.2f}"
    )
    print(
        "Server latency (ms): "
        f"p50={report['server_latency_p50_ms']:.2f}, "
        f"p95={report['server_latency_p95_ms']:.2f}, "
        f"p99={report['server_latency_p99_ms']:.2f}"
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--requests", type=int, default=500)
    parser.add_argument("--concurrency", type=int, default=20)
    parser.add_argument("--url", default="http://127.0.0.1:8000/score")
    args = parser.parse_args()
    asyncio.run(
        run_benchmark(
            requests=args.requests,
            concurrency=args.concurrency,
            url=args.url,
        )
    )


if __name__ == "__main__":
    main()

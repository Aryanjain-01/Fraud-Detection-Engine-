"""Streamlit dashboard for recent fraud scoring audit events."""

import json
import os
import time
from collections import Counter
from pathlib import Path
from uuid import uuid4

import httpx
import joblib
import pandas as pd
import psycopg
import streamlit as st
import streamlit.components.v1 as components
from psycopg.rows import dict_row

from dashboard.cardholder import render_cardholder
from src.monitoring.drift import evaluate_drift
from src.simulator.stream_replay import row_to_payload

DATABASE_URL = os.getenv(
    "DATABASE_URL", "postgresql://fraud:fraud@localhost:5432/fraud_db"
)


transaction_globe = components.declare_component(
    "transaction_globe", path=str(Path(__file__).with_name("globe"))
)


WINDOWS = {"Last hour": (60, 1), "Last 24 hours": (1440, 30), "Last 7 days": (10080, 240)}


def fetch_dashboard_data(minutes, bucket_minutes):
    """Use audit time for both the full-window aggregates and the bounded event feed."""
    with psycopg.connect(DATABASE_URL, row_factory=dict_row) as connection:
        connection.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY")
        recent_cursor = connection.execute(
            """
            SELECT id, transaction_id, merch_lat, merch_long, merchant, category, amt,
                   decision, risk_score, model_version, triggered_rules, reason_codes,
                   latency_ms, created_at
            FROM audit_logs WHERE created_at >= now() - make_interval(mins => %s)
            ORDER BY created_at DESC, id DESC LIMIT 500
            """, (minutes,),
        )
        recent = pd.DataFrame(recent_cursor.fetchall(), columns=[c.name for c in recent_cursor.description])
        summary = connection.execute(
            """
            SELECT now() AS as_of, count(*) AS total, coalesce(sum(amt), 0) AS volume,
                   count(DISTINCT cc_num) AS cards, count(DISTINCT merchant) AS merchants,
                   count(*) FILTER (WHERE decision = 'APPROVE') AS approvals,
                   count(*) FILTER (WHERE decision = 'STEP_UP_OTP') AS challenges,
                   count(*) FILTER (WHERE decision = 'BLOCK') AS blocks,
                   coalesce(sum(amt) FILTER (WHERE decision = 'BLOCK'), 0) AS blocked_amount,
                   avg(latency_ms) AS mean_latency,
                   percentile_cont(0.95) WITHIN GROUP (ORDER BY latency_ms) AS p95,
                   count(*) FILTER (WHERE created_at >= now() - interval '1 minute') AS rpm
            FROM audit_logs WHERE created_at >= now() - make_interval(mins => %s)
            """, (minutes,),
        ).fetchone()
        buckets = connection.execute(
            """
            SELECT date_bin(make_interval(mins => %s), created_at, timestamptz '2000-01-01 UTC')
                   AS bucket, decision, count(*) AS transactions
            FROM audit_logs WHERE created_at >= now() - make_interval(mins => %s)
            GROUP BY bucket, decision ORDER BY bucket
            """, (bucket_minutes, minutes),
        ).fetchall()
    return recent, summary, buckets


def global_demo_rows():
    """A reproducible synthetic itinerary for the globe demo."""
    locations = [
        ("London", 51.51, -0.13), ("Paris", 48.86, 2.35),
        ("Nairobi", -1.29, 36.82), ("Mumbai", 19.08, 72.88),
        ("São Paulo", -23.55, -46.63), ("Dubai", 25.20, 55.27),
        ("Lagos", 6.52, 3.38), ("New York", 40.71, -74.01),
        ("Singapore", 1.35, 103.82), ("Tokyo", 35.68, 139.69),
    ]
    records = []
    for idx in range(200):
        city, lat, lon = locations[idx % len(locations)]
        records.append({
            "cc_num": f"sample-{idx % 30}", "merchant": f"{city} Market",
            "category": "grocery_pos", "amt": round(8 + idx * 11.79 % 380, 2),
            "merch_lat": lat, "merch_long": lon, "unix_time": 1750000000 + idx * 60,
        })
        if idx % 12 == 2:
            records[-1]["amt"] += 25000  # Exercise the existing hard-limit rule.
    return pd.DataFrame(records)


@st.cache_data(show_spinner=False)
def demo_rows():
    columns = ["cc_num", "merchant", "category", "amt", "merch_lat", "merch_long", "unix_time"]
    rows = pd.read_parquet("data/processed/test.parquet", columns=columns)
    return rows.sort_values("unix_time", kind="stable").head(200).reset_index(drop=True)


@st.cache_data(show_spinner="Preparing validation scores…")
def validation_reference(baseline_path, model_dir, file_versions):
    metadata = json.loads((model_dir / "model_metadata.json").read_text())
    baseline = pd.read_parquet(baseline_path, columns=metadata["features"])
    model = joblib.load(model_dir / "fraud_lgbm_pipeline.joblib")
    return baseline["amt"].to_numpy(), model.predict_proba(baseline[metadata["features"]])[:, 1]


def send_demo_transaction():
    state = st.session_state
    rows = global_demo_rows() if state.demo_source == "Global samples" else demo_rows()
    if state.demo_index >= len(rows):
        state.demo_running = False
        return
    payload = row_to_payload(rows.iloc[state.demo_index], state.demo_index).model_dump()
    # Each replay has independent Redis card histories and unique audit IDs.
    payload["transaction_id"] = f"{state.demo_id}_{payload['transaction_id']}"
    payload["cc_num"] = f"{state.demo_id}_{payload['cc_num']}"
    url = os.getenv("SCORING_URL", "http://127.0.0.1:8000/score")
    response = httpx.post(url, json=payload, timeout=10)
    response.raise_for_status()
    state.demo_index += 1
    if state.demo_index == len(rows):
        state.demo_running = False


def scorecards(data, period):
    total = data["total"]
    def share(count):
        return f"{100 * count / total:.1f}% of decisions" if total else "No decisions yet"

    def latency(value):
        return f"{value:.1f} ms" if value is not None else "—"

    cards = [
        ("Scored transactions", f"{total:,}", f"{data['rpm']:,} in the last minute", "inherit"),
        ("Payment volume", f"${data['volume']:,.2f}", f"{data['merchants']:,} distinct merchants", "inherit"),
        ("Active cards", f"{data['cards']:,}", "Distinct card identifiers", "inherit"),
        ("P95 scoring latency", latency(data["p95"]), f"Mean {latency(data['mean_latency'])}", "var(--orb-accent)"),
        ("Approved", f"{data['approvals']:,}", share(data["approvals"]), "var(--orb-ok)"),
        ("OTP challenges", f"{data['challenges']:,}", share(data["challenges"]), "var(--orb-otp)"),
        ("Blocked", f"{data['blocks']:,}", share(data["blocks"]), "var(--orb-block)"),
        ("Blocked volume", f"${data['blocked_amount']:,.2f}", "Value of blocked purchases", "var(--orb-block)"),
    ]
    tiles = "".join(
        f'<div class="ops-card" style="--tone:{accent}"><span>{label}</span>'
        f'<strong>{value}</strong><small>{detail}</small></div>'
        for label, value, detail, accent in cards
    )
    timestamp = pd.Timestamp(data["as_of"]).tz_convert("UTC")
    st.html(f'<div class="ops-head">Operations snapshot · {period.lower()}'
            f'<time>Updated {timestamp:%H:%M:%S} UTC</time></div><div class="ops-grid">{tiles}</div>')


def analytical_charts(recent, summary, buckets, minutes, bucket_minutes):
    traffic, performance = st.columns(2)
    traffic.subheader("Decision volume")
    traffic.caption(f"Transactions per {bucket_minutes}-minute interval · UTC")
    if buckets:
        trend = pd.DataFrame(buckets).pivot(index="bucket", columns="decision", values="transactions")
        end = pd.Timestamp(summary["as_of"]).tz_convert("UTC")
        freq = f"{bucket_minutes}min"
        index = pd.date_range((end - pd.Timedelta(minutes=minutes)).floor(freq), end.floor(freq), freq=freq)
        trend = trend.reindex(index=index, columns=["APPROVE", "STEP_UP_OTP", "BLOCK"]).fillna(0)
        traffic.bar_chart(trend[["APPROVE", "BLOCK", "STEP_UP_OTP"]], height=230)
    else:
        traffic.info("No scored transactions in this window.")
    performance.subheader("Scoring latency")
    performance.caption(f"Milliseconds per decision · latest {len(recent):,} in this window")
    if not recent.empty:
        performance.line_chart(recent.sort_values("created_at").set_index("created_at")["latency_ms"],
                               height=230)
    else:
        performance.info("Awaiting a decision.")


def retain_dashboard_view(previous: str) -> None:
    if st.session_state.syndicate_view is None:
        st.session_state.syndicate_view = previous


def main() -> None:
    st.set_page_config(page_title="Syndicate", layout="wide")
    st.html(Path(__file__).with_name("syndicate.css"))
    st.html('<header class="syn-banner"><span class="syn-mark" aria-hidden="true"></span>'
            '<h1>Syndicate</h1></header>')
    view = st.segmented_control(
        "Dashboard view", ["Operations", "Cardholder"], default="Operations",
        key="syndicate_view", label_visibility="collapsed",
        on_change=retain_dashboard_view,
        args=(st.session_state.get("syndicate_view", "Operations"),),
    )
    if view == "Cardholder":
        render_cardholder()
        return
    state = st.session_state
    state.setdefault("demo_running", False)
    state.setdefault("demo_index", 0)
    range_col, live_col = st.columns([3, 1], vertical_alignment="center")
    period = range_col.radio("Reporting window", list(WINDOWS), index=1, horizontal=True)
    live = live_col.toggle("Live updates", value=True)
    if not live:
        st.button("Refresh")
    with st.expander("Transaction replay", expanded=False):
        st.radio("Replay source", ["Global samples", "Holdout replay"], horizontal=True,
                 disabled=state.demo_running, key="demo_source",
                 help="Replay up to 200 sample purchases, one every two seconds.")
        start_col, stop_col = st.columns(2)
        if start_col.button("Start demo", disabled=state.demo_running):
            state.demo_id = "demo_" + uuid4().hex[:10]
            state.demo_index = 0
            state.demo_running = True
            state.next_send = 0
            st.rerun()
        if stop_col.button("Stop demo", disabled=not state.demo_running):
            state.demo_running = False
            st.rerun()

    @st.fragment(run_every=2 if live or state.demo_running else None)
    def refresh_monitor():
        if state.demo_running and time.monotonic() >= state.next_send:
            try:
                send_demo_transaction()
            except (httpx.HTTPError, OSError, ValueError) as error:
                state.demo_running = False
                state.demo_error = str(error)
            state.next_send = time.monotonic() + 1.5
            if not state.demo_running:
                st.rerun()
        if "demo_error" in state:
            st.warning(f"Replay stopped: {state.pop('demo_error')}")
        if state.demo_index:
            st.caption(f"This replay has scored {state.demo_index} sample transactions.")
        render_monitor(period)

    refresh_monitor()


def render_monitor(period: str) -> None:
    minutes, bucket_minutes = WINDOWS[period]
    try:
        recent, summary, buckets = fetch_dashboard_data(minutes, bucket_minutes)
    except psycopg.Error as error:
        st.error(f"Could not load audit data: {error}")
        st.stop()

    overview, alerts_tab, model_tab = st.tabs(["Activity overview", "Alert investigation", "Model drift"])
    with overview:
        event_columns = ["id", "merchant", "amt", "decision", "merch_lat", "merch_long", "created_at"]
        events = json.loads(recent[event_columns].head(100).to_json(orient="records", date_format="epoch"))
        transaction_globe(events=events, key="transaction-map", default=None)
        scorecards(summary, period)
        analytical_charts(recent, summary, buckets, minutes, bucket_minutes)
        st.subheader("Latest decisions")
        st.dataframe(recent[["created_at", "merchant", "amt", "decision", "risk_score", "transaction_id"]].head(12),
                     hide_index=True, column_config={"amt": st.column_config.NumberColumn("Amount", format="dollar")})
    with alerts_tab:
        render_alerts(recent)
    with model_tab:
        render_drift(recent)


def render_alerts(recent):
    rules = Counter(str(rule).split(" (", 1)[0] for fired in recent["triggered_rules"]
                    for rule in (fired or []))
    st.subheader("Rule triggers")
    st.caption(f"Most recent {len(recent):,} decisions in the selected window · one count per fired rule")
    if rules:
        st.dataframe(pd.DataFrame(rules.most_common(), columns=["Rule", "Triggers"]), hide_index=True)
    else:
        st.info("No hard rules fired in these decisions.")
    st.subheader("Live Alerts")
    alert_filter = st.selectbox(
        "Decision filter", ["All alerts", "BLOCK", "STEP_UP_OTP"]
    )
    merchant_filter = st.text_input("Filter merchant")
    alerts = recent[recent["decision"].isin(["BLOCK", "STEP_UP_OTP"])].copy()
    if alert_filter != "All alerts":
        alerts = alerts[alerts["decision"] == alert_filter]
    if merchant_filter:
        alerts = alerts[
            alerts["merchant"].str.contains(merchant_filter, case=False, na=False, regex=False)
        ]
    columns = [
        "transaction_id",
        "decision",
        "merchant",
        "amt",
        "risk_score",
        "triggered_rules",
        "reason_codes",
    ]
    st.dataframe(alerts[columns], use_container_width=True, hide_index=True)



def render_drift(recent):
    st.subheader("Model & Data Drift (PSI)")
    st.caption("Latest 500 decisions in the reporting window compared with the validation set.")
    live_drift_rows = recent.dropna(subset=["amt", "risk_score"])
    if len(live_drift_rows) < 50:
        st.info(
            f"Drift monitoring needs at least 50 live audit rows; "
            f"currently {len(live_drift_rows)} are available."
        )
    else:
        baseline_path = "data/processed/val.parquet"
        try:
            model_dir = Path(os.getenv("MODEL_DIR", "models"))
            versions = tuple(path.stat().st_mtime_ns for path in (
                Path(baseline_path), model_dir / "model_metadata.json",
                model_dir / "fraud_lgbm_pipeline.joblib",
            ))
            baseline_amts, baseline_scores = validation_reference(baseline_path, model_dir, versions)
            drift = evaluate_drift(
                baseline_amts=baseline_amts,
                live_amts=live_drift_rows["amt"].to_numpy(),
                baseline_scores=baseline_scores,
                live_scores=live_drift_rows["risk_score"].to_numpy(),
            )
            drift_columns = st.columns(3)
            drift_columns[0].metric("Amount PSI", f"{drift['amt_psi']:.4f}")
            drift_columns[1].metric("Risk Score PSI", f"{drift['risk_score_psi']:.4f}")
            drift_columns[2].metric("Drift Status", drift["status"])
        except (FileNotFoundError, KeyError, OSError, ValueError) as error:
            st.info(f"Drift baseline unavailable ({error}); expected {baseline_path}.")


if __name__ == "__main__":
    main()

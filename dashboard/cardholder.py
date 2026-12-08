"""Session-scoped cardholder demo backed by the real scoring API."""

import os
import re
import time
from html import escape
from uuid import uuid4

import httpx
import streamlit as st
from pydantic import ValidationError

from src.serving.schemas import ScoreResponse, TransactionRequest

MOCK_CARDS = {
    "amex": ("American Express", "4829"),
    "hsbc": ("HSBC", "6721"),
    "dbs": ("DBS Bank", "9012"),
    "hdfc": ("HDFC Bank", "3456"),
}
SAMPLES = {
    "Everyday purchase · $24.50": ("Sample Grocery", "grocery_pos", 24.50),
    "Unusual purchase · $26,000": ("Sample Electronics", "shopping_pos", 26000.00),
}
DECISION_LABELS = {
    "APPROVE": "Approved",
    "STEP_UP_OTP": "Verification suggested",
    "BLOCK": "Flagged for review",
}
CHECK_SUMMARIES = {
    "APPROVE": "No suspicious activity detected in this sample purchase.",
    "STEP_UP_OTP": "This sample purchase needs additional verification.",
    "BLOCK": "Suspicious activity flagged on this sample purchase.",
}
RULE_EXPLANATIONS = {
    "BLACKLISTED_MERCHANT": "The merchant matched the demo’s watchlist.",
    "IMPOSSIBLE_TRAVEL": "The purchases were too far apart for the time between them.",
    "EXCEEDS_HARD_LIMIT": "The purchase exceeded the demo’s transaction limit.",
}


def score_sample(card_id: str, scenario: str) -> tuple[TransactionRequest, ScoreResponse]:
    merchant, category, amount = SAMPLES[scenario]
    purchase = TransactionRequest(
        transaction_id=f"cardholder_{uuid4().hex}",
        cc_num=card_id,
        merchant=merchant,
        category=category,
        amt=amount,
        merch_lat=51.51,
        merch_long=-0.13,
        unix_time=int(time.time()),
    )
    url = os.getenv("SCORING_URL", "http://127.0.0.1:8000/score")
    response = httpx.post(url, json=purchase.model_dump(mode="json"), timeout=10)
    response.raise_for_status()
    return purchase, ScoreResponse.model_validate_json(response.content)


def render_mock_card(card_key: str, name: str, last_four: str) -> None:
    state = st.session_state
    card_id = state.cardholder_ids[card_key]
    selected = state.cardholder_active == card_key
    needs_review = sum(
        score.decision != "APPROVE"
        and score.transaction_id not in state.cardholder_reviews
        for _, score in state.cardholder_activity.get(card_id, [])
    )
    status = f"{needs_review} to review" if needs_review else "Ready for sample purchases"
    selected_class = " mock-card-selected" if selected else ""
    button_label = f"{name} selected" if selected else f"Use {name}"
    with st.container(key=f"mock_card_{card_key}"):
        st.html(
            f'<div class="mock-card{selected_class}">'
            f'<div class="mock-card-top"><strong>{escape(name)}</strong>'
            '<span class="mock-card-chip" aria-hidden="true"></span></div>'
            f'<div class="mock-card-number">•••• {escape(last_four)}</div>'
            f'<div class="mock-card-status">{status}</div></div>'
        )
        if st.button(
            button_label, key=f"select_card_{card_key}", width="stretch", disabled=selected,
        ):
            state.cardholder_active = card_key
            st.rerun()


def render_custom_card() -> None:
    state = st.session_state
    with st.expander("Enter sample card details", expanded=True):
        with st.form("cardholder_setup"):
            nickname = st.text_input("Demo card nickname", value="Everyday card", max_chars=24)
            last_four = st.text_input("Four sample digits", value="4242", max_chars=4)
            submitted = st.form_submit_button("Use this demo card")
        if submitted:
            if not nickname.strip() or not re.fullmatch(r"[0-9]{4}", last_four):
                st.error("Enter a nickname and exactly four demo digits.")
                return
            if "custom" not in state.cardholder_ids:
                state.cardholder_ids["custom"] = f"demo_card_{uuid4().hex}"
            state.cardholder_custom = (nickname.strip(), last_four)
            state.cardholder_active = "custom"
            st.rerun()


def render_cardholder() -> None:
    st.subheader("Check a demo card")
    st.caption(
        "Enter sample card details or pick a mock card. "
        "The check only covers simulated purchases. Use fictional details."
    )
    state = st.session_state
    if "cardholder_ids" not in state:
        state.cardholder_ids = {key: f"demo_card_{uuid4().hex}" for key in MOCK_CARDS}
        state.cardholder_active = "amex"
        state.cardholder_activity = {}
        state.cardholder_reviews = {}

    if "cardholder_custom" in state:
        render_mock_card("custom", *state.cardholder_custom)
    else:
        render_custom_card()

    st.subheader("Mock cards")
    items = list(MOCK_CARDS.items())
    for offset in range(0, len(items), 2):
        for column, (card_key, (name, last_four)) in zip(
            st.columns(2), items[offset:offset + 2], strict=True
        ):
            with column:
                render_mock_card(card_key, name, last_four)
    active = state.cardholder_active
    name, last_four = state.cardholder_custom if active == "custom" else MOCK_CARDS[active]
    card_id = state.cardholder_ids[active]
    activity = state.cardholder_activity.setdefault(card_id, [])
    st.subheader("Run a fraud check")
    st.text(f"{name}  •••• {last_four}")
    with st.form("cardholder_purchase"):
        scenario = st.selectbox("Sample purchase", list(SAMPLES))
        submitted = st.form_submit_button("Check sample purchase", type="primary")
    if submitted:
        try:
            purchase, score = score_sample(card_id, scenario)
        except (httpx.HTTPError, ValidationError):
            st.error("The scoring service is unavailable. Try another sample in a moment.")
        else:
            activity.insert(0, (purchase, score))
            if len(activity) > 20:
                expired, _ = activity.pop()
                state.cardholder_reviews.pop(expired.transaction_id, None)
            st.rerun()

    if not activity:
        st.info("Run a sample purchase to see the result for this card.")
        return

    purchase, score = activity[0]
    st.subheader("Latest check")
    summary = CHECK_SUMMARIES[score.decision]
    show_status = {"APPROVE": st.success, "STEP_UP_OTP": st.warning, "BLOCK": st.error}
    show_status[score.decision](summary)
    st.caption(f"{purchase.merchant} · ${purchase.amt:,.2f} · Simulated purchase")
    if score.decision != "APPROVE":
        render_review(score)

    if len(activity) > 1:
        st.subheader("Earlier purchases")
    for purchase, score in activity[1:]:
        label = DECISION_LABELS[score.decision]
        with st.expander(f"{purchase.merchant} · ${purchase.amt:,.2f} · {label}"):
            if score.decision == "APPROVE":
                st.write("This sample cleared the scoring checks.")
                continue
            render_review(score)


def render_review(score: ScoreResponse) -> None:
    if score.triggered_rules:
        for rule in score.triggered_rules:
            explanation = RULE_EXPLANATIONS.get(rule.split(" (", 1)[0])
            if explanation:
                st.write(explanation)
    else:
        st.write("The model found that the purchase matched a higher-risk pattern.")

    reviews = st.session_state.cardholder_reviews
    options = ["I recognize this", "I don’t recognize this"]
    saved = reviews.get(score.transaction_id)
    verdict = st.radio(
        "Do you recognize this purchase?",
        options,
        index=options.index(saved) if saved else None,
        key=f"cardholder_review_{score.transaction_id}",
    )
    if verdict and verdict != saved:
        reviews[score.transaction_id] = verdict
        st.rerun()
    if verdict == "I recognize this":
        st.success("Marked as recognized for this session.")
    elif verdict == "I don’t recognize this":
        st.warning(
            "If this happens on your real card, contact the issuer through its official app "
            "or the number on the back of your card. Ask how to secure the card and report "
            "the purchase."
        )

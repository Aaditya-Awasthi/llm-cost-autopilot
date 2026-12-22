import httpx
import pandas as pd
import streamlit as st

from autopilot.db import Database
from autopilot.registry import load_registry
from autopilot.router import load_routing_config
from autopilot.stats import compute_stats, daily_costs

st.set_page_config(page_title="LLM Cost Autopilot", layout="wide")
st.title("LLM Cost Autopilot")
API_URL = "http://127.0.0.1:8000/v1/completions"

st.subheader("Try it")
prompt = st.text_area("Prompt", height=100)
if st.button("Send") and prompt.strip():
    try:
        reply = httpx.post(
            API_URL,
            json={"messages": [{"role": "user", "content": prompt}]},
            timeout=120,
        )
        reply.raise_for_status()
    except httpx.HTTPError as error:
        st.error(f"API call failed (is uvicorn running?): {error}")
    else:
        data = reply.json()
        info = data["autopilot"]
        st.write(data["choices"][0]["message"]["content"])
        st.caption(
            f"Routed to {info['model']} (tier {info['tier']}): {info['reason']} "
            f"· ${info['cost_usd']:.6f} · {info['latency_s']:.2f}s"
        )
routing = load_routing_config()
reference = load_registry()[routing.reference_model]
frame = Database().fetch_all()

if frame.empty:
    st.info("No requests logged yet. Run `python scripts/run_traffic.py` first.")
    st.stop()

stats = compute_stats(frame, reference)

a, b, c, d = st.columns(4)
a.metric("Net cost reduction", f"{stats.net_savings_pct:.0f}%")
b.metric("Gross cost reduction", f"{stats.gross_savings_pct:.0f}%")
c.metric("Requests", stats.requests)
d.metric("Escalation rate (verified)", f"{stats.escalation_rate:.0%}")

st.caption(
    f"Estimated at list prices against always using {reference.model_id}. "
    f"Would have cost ${stats.baseline_cost_usd:.4f}; routed cost "
    f"${stats.routed_cost_usd:.4f} plus ${stats.verifier_cost_usd:.4f} verification. "
    "Assumes the strongest model would use the same token counts."
)

left, right = st.columns(2)
with left:
    st.subheader("Cost per day")
    st.bar_chart(daily_costs(frame, reference))
with right:
    st.subheader("Routing distribution")
    st.bar_chart(pd.Series(stats.routing_distribution))

left, right = st.columns(2)
with left:
    st.subheader("Judge score distribution")
    scores = frame["quality_score"].dropna().astype(int).value_counts().sort_index()
    st.bar_chart(scores)
with right:
    st.subheader("Escalation rate over time")
    verified = frame[frame["quality_score"].notna()].copy()
    verified["day"] = pd.to_datetime(verified["created_at"]).dt.date
    st.line_chart(verified.groupby("day")["escalated"].mean())
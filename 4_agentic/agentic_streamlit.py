"""Credit officer cockpit for the Credit Early-Warning Agent.

Start from the folder 4_agentic:
    streamlit run agentic_streamlit.py
Offline mode (recorded responses of the public MCP servers):
    set MCP_MODE=replay   (Windows)   |   export MCP_MODE=replay   (macOS/Linux)
"""
import asyncio
import json
import sys
import uuid
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent / "studio"))
import agentic  # noqa: E402  – the LangGraph graph (also used by LangGraph Studio)
from langgraph.checkpoint.memory import InMemorySaver  # noqa: E402
from langgraph.types import Command  # noqa: E402

STATUS_ICON = {"GREEN": "🟢", "AMBER": "🟠", "RED": "🔴"}

st.set_page_config(page_title="Credit Early-Warning Cockpit", page_icon="🏦", layout="wide")


@st.cache_resource
def get_graph():
    """Compile the graph once, with a checkpointer so that it can pause for approval."""
    return agentic.builder.compile(checkpointer=InMemorySaver())


def run(coro):
    return asyncio.run(coro)


async def stream(graph, inputs, config):
    """Run the graph until it finishes or pauses; return the interrupt payload (if any)."""
    async for update in graph.astream(inputs, config, stream_mode="updates"):
        if "__interrupt__" in update:
            return update["__interrupt__"][0].value
    return None


async def call_loan_book(tool_name: str, args: dict | None = None) -> str:
    tools = {t.name: t for t in (await agentic.get_tools())["loan_book"]}
    return await tools[tool_name].ainvoke(args or {})


graph = get_graph()
state = st.session_state
state.setdefault("thread_id", None)
state.setdefault("interrupt", None)

# ---------------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------------
st.sidebar.title("🏦 Demo Bank")
st.sidebar.caption("Credit Early-Warning Cockpit · fictitious bank, public data")
officer = st.sidebar.text_input("Credit officer", value="Jane Doe")
request = st.sidebar.text_area("Request", value="Run the early-warning screening for the whole portfolio.")
st.sidebar.caption(f"MCP mode: **{agentic.MCP_MODE}** · model: **{agentic.llm.model_name}**")

if st.sidebar.button("▶️ Run screening", type="primary", use_container_width=True):
    state.thread_id = str(uuid.uuid4())
    config = {"configurable": {"thread_id": state.thread_id}, "max_concurrency": 3}
    with st.spinner("The agent is screening the borrowers – this takes about 1–2 minutes ..."):
        state.interrupt = run(stream(graph, {"messages": [("user", request)]}, config))

# ---------------------------------------------------------------------------------
# Loan book
# ---------------------------------------------------------------------------------
st.header("Loan book")
portfolio = pd.DataFrame(json.loads(run(call_loan_book("get_portfolio"))))
portfolio["watchlist_status"] = portfolio["watchlist_status"].map(lambda s: f"{STATUS_ICON[s]} {s}")
st.dataframe(portfolio, hide_index=True, use_container_width=True)

if not state.thread_id:
    st.info("Start a screening in the sidebar.")
    st.stop()

config = {"configurable": {"thread_id": state.thread_id}, "max_concurrency": 3}
values = graph.get_state(config).values

# ---------------------------------------------------------------------------------
# Assessments and approval
# ---------------------------------------------------------------------------------
st.header("Agent assessments")
for a in sorted(values.get("assessments", []), key=lambda a: ["RED", "AMBER", "GREEN"].index(a.proposed_status)):
    title = (f"{STATUS_ICON[a.proposed_status]} {a.company_name} ({a.ticker}) – "
             f"{a.current_status} → {a.proposed_status}")
    with st.expander(title, expanded=a.proposed_status != "GREEN"):
        st.markdown(a.memo)
        st.dataframe(pd.DataFrame([s.model_dump() for s in a.signals]), hide_index=True, use_container_width=True)

if state.interrupt:
    st.header("✍️ Your decision")
    st.caption("Credit policy: every proposed status change and every AMBER/RED status must be approved by a credit officer.")
    decisions = {}
    for p in state.interrupt["proposals"]:
        decisions[p["ticker"]] = st.radio(
            f"**{p['ticker']}**: {STATUS_ICON[p['current']]} {p['current']} → {STATUS_ICON[p['proposed']]} {p['proposed']}",
            ["approve", "reject"], horizontal=True, key=f"decision_{p['ticker']}")
    if st.button("Submit decisions", type="primary"):
        with st.spinner("Updating the loan book ..."):
            state.interrupt = run(stream(graph, Command(resume=decisions | {"officer": officer}), config))
        st.rerun()
elif values.get("final_answer"):
    st.header("Result")
    st.markdown(values["final_answer"])
    st.subheader("Audit trail")
    st.code(run(call_loan_book("get_watchlist_history")), language="json")

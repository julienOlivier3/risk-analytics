"""Credit Early-Warning Agent – LangGraph graph used by LangGraph Studio and the Streamlit app.

This file mirrors the graph that is developed step by step in ``agentic.ipynb``.

Graph:  START → select_borrowers →(Send, per borrower)→ screen_borrower → human_review
        → write_back → report → END

Environment variables:
    OPENAI_API_KEY, TAVILY_API_KEY   required
    MCP_MODE                         "live" (default) or "replay" (offline, uses data/mcp_cache)
    LLM_MODEL                        default "gpt-6-luna"
"""
import operator
import os
import sys
from datetime import date
from pathlib import Path
from typing import Annotated, Dict, List, Literal, Optional, TypedDict

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.types import Send, interrupt
from pydantic import BaseModel, Field

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # make ../util.py importable
from util import (EDGAR_TOOLS, LOAN_BOOK_READ_TOOLS, TAVILY_TOOLS, calculate_credit_ratios,  # noqa: E402
                  get_llm_model, get_mcp_tools, load_skill_catalog, make_skill_tools,
                  skills_system_prompt, start_local_mcp_servers)

load_dotenv(Path(__file__).resolve().parent.parent.parent / ".env")

MCP_MODE = os.getenv("MCP_MODE", "live")
SKILLS_PROMPT = skills_system_prompt(load_skill_catalog())     # level 1 of the skills, read once at start-up
# Local MCP servers (SEC EDGAR, loan book) run as long-lived HTTP processes shared by all agent runs.
start_local_mcp_servers(("loan_book",) if MCP_MODE == "replay" else ("edgar", "loan_book"))
llm = get_llm_model(llm_type="openai", model_name=os.getenv("LLM_MODEL", "gpt-6-luna"))

Status = Literal["GREEN", "AMBER", "RED"]


# ---------------------------------------------------------------------------------
# Schemas
# ---------------------------------------------------------------------------------
class BorrowerSelection(BaseModel):
    tickers: Optional[List[str]] = Field(
        description="Tickers of the borrowers the user asks about. None if the user asks about the whole portfolio.")


class Signal(BaseModel):
    source: Literal["financials", "8-K", "insider", "news", "loan book"] = Field(description="Where the signal comes from.")
    description: str = Field(description="What the signal is, in one sentence.")
    evidence: str = Field(description="Concrete evidence: figure + period, filing item + date, or news source + date.")
    severity: Literal["none", "low", "medium", "high", "hard_trigger"]


class EarlyWarningAssessment(BaseModel):
    ticker: str
    company_name: str
    current_status: Status = Field(description="Watchlist status according to the loan book.")
    target_status: Status = Field(description="Target status implied by the signals (decision rules 1-3).")
    proposed_status: Status = Field(description="Proposed status after applying decision rule 4 (one-notch rule).")
    signals: List[Signal]
    decision_rule: str = Field(description="Which decision rule of the early-warning-signals skill was applied.")
    memo: str = Field(description="Credit early-warning memo in Markdown, following the credit-memo skill.")


class OverallState(MessagesState):
    tickers: List[str]
    assessments: Annotated[List[EarlyWarningAssessment], operator.add]
    decisions: Dict[str, str]
    final_answer: str


class BorrowerState(TypedDict):
    ticker: str


# ---------------------------------------------------------------------------------
# Tools (loaded once, lazily)
# ---------------------------------------------------------------------------------
_TOOLS: Dict[str, list] = {}


async def get_tools() -> Dict[str, list]:
    if not _TOOLS:
        _TOOLS["research"] = (await get_mcp_tools(("edgar",), EDGAR_TOOLS, mode=MCP_MODE)
                              + await get_mcp_tools(("tavily",), TAVILY_TOOLS, mode=MCP_MODE)
                              + await get_mcp_tools(("loan_book",), LOAN_BOOK_READ_TOOLS)
                              + make_skill_tools() + [calculate_credit_ratios])
        _TOOLS["loan_book"] = await get_mcp_tools(("loan_book",))
    return _TOOLS


# ---------------------------------------------------------------------------------
# Nodes
# ---------------------------------------------------------------------------------
selection_instruction = """You help a credit officer of Demo Bank. This is the bank's loan book:
{portfolio}

Which borrowers does the following request refer to? Map company names to tickers from the loan book.
If the request refers to the whole portfolio (or to no specific company), return None.

Request: ```{message}```"""


async def select_borrowers(state: OverallState):
    tools = {t.name: t for t in (await get_tools())["loan_book"]}
    portfolio = await tools["get_portfolio"].ainvoke({})
    selection = await llm.with_structured_output(BorrowerSelection).ainvoke(
        selection_instruction.format(portfolio=portfolio, message=state["messages"][-1].content))
    if selection.tickers:
        return {"tickers": [t.upper() for t in selection.tickers]}
    import json
    return {"tickers": [b["ticker"] for b in json.loads(portfolio)]}


def route_borrowers(state: OverallState):
    """Map step: screen every selected borrower in parallel."""
    return [Send("screen_borrower", {"ticker": t}) for t in state["tickers"]]


screening_instruction = """You are a credit analyst at Demo Bank. Today is {today}.
Screen the borrower with ticker {ticker} for credit early-warning signals.

1. Get the borrower's loan-book details (`get_borrower`).
2. Load the skill `early-warning-signals` and follow it (it uses the skill `credit-ratio-analysis`).
3. Determine the target status (decision rules 1-3) and the proposed status (decision rule 4).
4. Load the skill `credit-memo` and write the memo.
5. Return your structured assessment. Base every statement on tool results only.

{skills}"""


async def screen_borrower(state: BorrowerState):
    """ReAct sub-agent with MCP tools + skills; returns a structured assessment."""
    agent = create_agent(
        llm,
        tools=(await get_tools())["research"],
        system_prompt=screening_instruction.format(
            today=date.today().isoformat(), ticker=state["ticker"], skills=SKILLS_PROMPT),
        response_format=EarlyWarningAssessment)
    result = await agent.ainvoke({"messages": [HumanMessage(f"Screen borrower {state['ticker']}.")]},
                                 {"recursion_limit": 80})
    return {"assessments": [result["structured_response"]]}


def human_review(state: OverallState):
    """Four-eyes principle: a credit officer approves or rejects every proposed status change
    and confirms every AMBER/RED status."""
    proposals = [a for a in state["assessments"]
                 if a.proposed_status != a.current_status or a.proposed_status != "GREEN"]
    if not proposals:
        return {"decisions": {}}
    decisions = interrupt({
        "question": "Approve the proposed watchlist statuses? Reply with {ticker: 'approve'|'reject', "
                    "'officer': '<your name>'}",
        "proposals": [{"ticker": a.ticker, "current": a.current_status, "proposed": a.proposed_status,
                       "memo": a.memo} for a in proposals]})
    return {"decisions": decisions}


async def write_back(state: OverallState):
    """Write approved changes to the loan book via our own MCP server (write tool)."""
    decisions = state.get("decisions") or {}
    officer = decisions.get("officer", "")
    tools = {t.name: t for t in (await get_tools())["loan_book"]}
    for a in state["assessments"]:
        if decisions.get(a.ticker) == "approve" and a.proposed_status != a.current_status:
            await tools["set_watchlist_status"].ainvoke({
                "ticker": a.ticker, "new_status": a.proposed_status,
                "rationale": a.decision_rule, "approved_by": officer})
    return {}


def report(state: OverallState):
    decisions = state.get("decisions") or {}
    lines = ["| Borrower | Current | Proposed | Decision |", "|---|---|---|---|"]
    for a in sorted(state["assessments"], key=lambda a: ["RED", "AMBER", "GREEN"].index(a.proposed_status)):
        decision = {"approve": "approved", "reject": "rejected"}.get(
            decisions.get(a.ticker), "no review needed" if a.proposed_status == "GREEN" else "pending")
        lines.append(f"| {a.company_name} ({a.ticker}) | {a.current_status} | {a.proposed_status} | {decision} |")
    return {"final_answer": "\n".join(lines)}


# ---------------------------------------------------------------------------------
# Graph
# ---------------------------------------------------------------------------------
builder = StateGraph(OverallState)
builder.add_node("select_borrowers", select_borrowers)
builder.add_node("screen_borrower", screen_borrower)
builder.add_node("human_review", human_review)
builder.add_node("write_back", write_back)
builder.add_node("report", report)

builder.add_edge(START, "select_borrowers")
builder.add_conditional_edges("select_borrowers", route_borrowers, ["screen_borrower"])
builder.add_edge("screen_borrower", "human_review")
builder.add_edge("human_review", "write_back")
builder.add_edge("write_back", "report")
builder.add_edge("report", END)

graph = builder.compile()   # LangGraph Studio adds its own checkpointer

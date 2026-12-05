"""Loan-book MCP server of the (fictitious) Demo Bank.

Exposes the bank's internal credit portfolio to AI agents via the Model Context Protocol:

* Tools      – read the portfolio and single borrowers, read the watchlist history and
               (write!) change a borrower's watchlist status
* Resource   – the bank's credit early-warning policy
* Prompt     – a reusable prompt template for a borrower review

Run standalone:
    python loan_book_server.py                                      # stdio transport
    python loan_book_server.py --transport streamable-http --port 9871   # HTTP transport
Run with the MCP Inspector for debugging:
    mcp dev loan_book_server.py

Note: a stdio MCP server must never print to stdout – stdout is the protocol channel.
"""
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

import pandas as pd
from mcp.server.fastmcp import FastMCP

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
LOAN_BOOK = DATA_DIR / "loan_book.csv"
WATCHLIST_LOG = DATA_DIR / "watchlist_changes.json"
POLICY = DATA_DIR / "credit_policy.md"

mcp = FastMCP("loan-book")


# ---------------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------------
def _load_changes() -> list[dict]:
    if WATCHLIST_LOG.exists():
        return json.loads(WATCHLIST_LOG.read_text(encoding="utf-8"))
    return []


def _load_portfolio() -> pd.DataFrame:
    """Loan book with the current watchlist status (latest approved change wins)."""
    df = pd.read_csv(LOAN_BOOK)
    for change in _load_changes():
        df.loc[df["ticker"] == change["ticker"], "watchlist_status"] = change["new_status"]
    return df


# ---------------------------------------------------------------------------------
# Tools (read)
# ---------------------------------------------------------------------------------
@mcp.tool()
def get_portfolio() -> str:
    """List all borrowers in the loan book with ticker, name, sector, exposure (USD m),
    internal rating (1 = best, 10 = worst) and current watchlist status."""
    df = _load_portfolio()
    cols = ["borrower_id", "ticker", "company_name", "sector", "drawn_musd", "limit_musd",
            "internal_rating", "watchlist_status"]
    return df[cols].to_json(orient="records")


@mcp.tool()
def get_borrower(ticker: str) -> str:
    """Get all loan-book details for one borrower by stock ticker, incl. facility, maturity,
    probability of default (pd_1y) and financial covenants (min_interest_coverage,
    min_current_ratio)."""
    df = _load_portfolio()
    row = df[df["ticker"].str.upper() == ticker.upper()]
    if row.empty:
        return f"No borrower with ticker '{ticker}' in the loan book."
    return row.iloc[0].to_json()


@mcp.tool()
def get_watchlist_history(ticker: str | None = None) -> str:
    """Get the log of approved watchlist status changes, optionally for one ticker."""
    changes = _load_changes()
    if ticker:
        changes = [c for c in changes if c["ticker"].upper() == ticker.upper()]
    return json.dumps(changes) if changes else "No watchlist changes recorded."


# ---------------------------------------------------------------------------------
# Tool (write) – only to be called after human approval
# ---------------------------------------------------------------------------------
@mcp.tool()
def set_watchlist_status(ticker: str,
                         new_status: Literal["GREEN", "AMBER", "RED"],
                         rationale: str,
                         approved_by: str) -> str:
    """Change the watchlist status of a borrower. WRITE OPERATION: only call this after a
    credit officer has approved the change; `approved_by` must name that officer."""
    df = _load_portfolio()
    row = df[df["ticker"].str.upper() == ticker.upper()]
    if row.empty:
        return f"No borrower with ticker '{ticker}' in the loan book."
    if not approved_by.strip():
        return "Rejected: a status change requires the name of the approving credit officer."
    old_status = row.iloc[0]["watchlist_status"]
    changes = _load_changes()
    changes.append({"ticker": ticker.upper(), "old_status": old_status, "new_status": new_status,
                    "rationale": rationale, "approved_by": approved_by,
                    "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds")})
    WATCHLIST_LOG.write_text(json.dumps(changes, indent=1), encoding="utf-8")
    return f"Watchlist status of {ticker.upper()} changed from {old_status} to {new_status}."


# ---------------------------------------------------------------------------------
# Resource and prompt
# ---------------------------------------------------------------------------------
@mcp.resource("loanbook://credit-policy")
def credit_policy() -> str:
    """The bank's credit early-warning policy (watchlist definitions and rules)."""
    return POLICY.read_text(encoding="utf-8")


@mcp.prompt()
def review_borrower(ticker: str) -> str:
    """Prompt template for an early-warning review of one borrower."""
    return (f"Perform a credit early-warning review of borrower {ticker}. Use the loan-book "
            f"details, the latest SEC filings and recent news. Propose a watchlist status "
            f"(GREEN/AMBER/RED) according to the credit policy and justify it with evidence.")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Loan-book MCP server of the Demo Bank")
    parser.add_argument("--transport", default="stdio", choices=["stdio", "streamable-http"])
    parser.add_argument("--port", type=int, default=9871)
    args = parser.parse_args()
    if args.transport == "streamable-http":
        mcp.settings.host = "127.0.0.1"       # only reachable from this machine
        mcp.settings.port = args.port
    mcp.run(transport=args.transport)

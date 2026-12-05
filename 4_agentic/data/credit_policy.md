# Demo Bank – Credit Early-Warning Policy (fictitious, for teaching purposes)

> The bank, its loan book (exposures, limits, ratings, covenants) and this policy are **fictitious**.
> Borrower names and tickers refer to real US-listed companies only to retrieve their **public** SEC filings and news.

## Watchlist statuses

| Status | Meaning | Required action |
|---|---|---|
| **GREEN** | No material early-warning signal. | Standard annual review. |
| **AMBER** | One or more early-warning signals that may weaken repayment capacity within 12 months. | Intensified monitoring, review within 3 months, no limit increases without credit committee approval. |
| **RED** | Signals indicating a significant deterioration or imminent risk of default (e.g. covenant breach, acceleration of debt, going-concern doubt, bankruptcy-related filings). | Transfer to intensive care / workout unit within 10 business days, freeze undrawn limits. |

## Rules

1. A status change proposed by an automated system (incl. AI agents) **must be approved by a credit officer** before it becomes effective (four-eyes principle).
2. Every status change must be documented with a rationale that cites the underlying evidence (filing, figure, news source).
3. A borrower can only be moved by **one notch per review** (GREEN → AMBER → RED), unless a hard trigger (see `early-warning-signals` skill) is present.
4. Data older than 15 months must not be used as evidence for a status decision.

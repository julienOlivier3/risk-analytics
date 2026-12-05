---
name: early-warning-signals
description: Use when screening a borrower for credit early-warning signals from SEC 8-K filings, insider activity and news, and when deciding which watchlist status (GREEN/AMBER/RED) to propose under the bank's credit policy.
---

# Early-warning signal screening

Work through the four signal sources below. Keep the number of tool calls small: this is a screening, not a
full credit review.

## 1. Material events (8-K filings)
1. `get_recent_filings` with `form_type="8-K"`, `days=90`, `limit=5`.
2. `analyze_8k` for at most the 3 most recent filings.
3. Classify every reported item with `reference/8k_items.md` (read it via `read_skill_file`).
   Routine items (2.02 results, 7.01/8.01 other events, 9.01 exhibits) are **not** signals on their own.

## 2. Financial ratios
Follow the skill `credit-ratio-analysis`.

## 3. Insider activity
`get_insider_summary` with `days=90`. The summary only counts Form 3/4/5 filings – it does **not** tell
whether insiders bought or sold. Treat it as weak, supporting evidence at most; never as the sole reason
for AMBER/RED.

## 4. Adverse news
`tavily_search` with `topic="news"`, `time_range="month"`, `max_results=5` and a query like
`"<company name> debt downgrade layoffs lawsuit default"`. Classify each relevant hit:

| Category | Examples | Severity |
|---|---|---|
| Credit | rating downgrade, missed payment, covenant waiver, refinancing difficulties | high |
| Legal / regulatory | major lawsuit, fine, investigation, recall | medium |
| Operational | production halt, strike, supply-chain disruption, large layoffs | medium |
| Management | sudden CEO/CFO exit, auditor change | medium |
| Market | share price fall, analyst downgrade | low |

Ignore promotional content, opinion pieces without facts, and news older than 3 months.

## Decision rules
First determine the **target status** from the signals, then apply the one-notch rule.

1. **Target RED** – any hard trigger: covenant breach; 8-K items 1.03 (bankruptcy), 2.04 (acceleration
   of obligations), 4.02 (non-reliance on financial statements); credible news of a missed payment or
   default; going-concern doubt.
2. **Target AMBER** – no hard trigger, but at least one of: one high signal; two medium/high signals from
   different sources; two or more ratios in the RED band.
3. **Target GREEN** – otherwise.
4. **Proposed status**:
   - target equals current status → keep the current status (meeting the AMBER criteria again is
     **not** a reason to move an AMBER borrower to RED);
   - target RED because of a hard trigger → RED, regardless of the current status;
   - otherwise move **exactly one notch** from the current status towards the target
     (e.g. current GREEN, target AMBER → AMBER; current AMBER, target GREEN → GREEN;
     current RED, target GREEN → AMBER).
5. In `decision_rule`, state the target status, the rule number that determined it, and the result of step 4.
- Every signal must cite its evidence (filing accession/date, ratio + period, or news URL + date).
  If a source could not be checked (tool error, offline), say so – do not guess.

---
name: credit-ratio-analysis
description: Use when assessing a borrower's financial strength from SEC XBRL data. Explains which metrics to request (incl. XBRL tag aliases), how to check data freshness, how to compute ratios with the calculate_credit_ratios tool and how to interpret them against thresholds and loan covenants.
---

# Credit ratio analysis

## Step 1 – Request the metrics with ALL tag aliases
Companies change XBRL tags over time. A tag that is no longer used still returns its **last** value,
which can be many years old. Therefore call `get_key_metrics` once with this full list:

```
Revenues, RevenueFromContractWithCustomerExcludingAssessedTax,
OperatingIncomeLoss, InterestExpense, InterestExpenseNonoperating, InterestExpenseDebt,
InterestAndDebtExpense, InterestExpenseNet,
LongTermDebt, LongTermDebtNoncurrent, LongTermDebtCurrent,
CashAndCashEquivalentsAtCarryingValue, StockholdersEquity,
Assets, Liabilities, AssetsCurrent, LiabilitiesCurrent,
NetCashProvidedByUsedInOperatingActivities
```

## Step 2 – Pick the freshest value per economic item and check freshness
| Economic item | Aliases (use the one with the most recent `period`) |
|---|---|
| Revenue | Revenues, RevenueFromContractWithCustomerExcludingAssessedTax |
| Interest expense | InterestExpense, InterestExpenseNonoperating, InterestExpenseDebt, InterestAndDebtExpense, InterestExpenseNet |
| Total debt | LongTermDebt; if missing: LongTermDebtNoncurrent + LongTermDebtCurrent |

- **Discard any value whose `period` is more than 15 months before today** (credit policy rule 4). Say so explicitly.
- Flow items (operating income, interest expense, operating cash flow) from a 10-Q refer to the reported
  period, not a full year. Do **not** annualise. Only combine flow items from the **same period and form**.

## Step 3 – Compute ratios with the tool, never in your head
Call `calculate_credit_ratios` with the selected values (in USD, as reported).

## Step 4 – Interpret
Read `reference/thresholds.md` (via `read_skill_file`) and compare each ratio with the thresholds.
Also compare with the borrower's **covenants** from the loan book (`min_interest_coverage`,
`min_current_ratio`). A covenant breach is a hard trigger (see skill `early-warning-signals`).

## Output
A short list: each ratio with value, period, threshold band (GREEN/AMBER/RED) and one sentence of interpretation.
Mention missing or stale data as a limitation.

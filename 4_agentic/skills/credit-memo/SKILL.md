---
name: credit-memo
description: Use when writing a credit early-warning memo for a borrower after the signals have been collected. Provides the bank's memo template and writing rules.
---

# Writing a credit early-warning memo

1. Read the template `templates/memo_template.md` via `read_skill_file` and fill in every section.
2. Writing rules:
   - Audience: credit officer and credit committee. Factual, concise, max. ~250 words.
   - Every statement about the borrower must be backed by evidence from your tool results
     (filing date/accession, ratio + period, news source + date). **No evidence, no statement.**
   - Separate facts (what the data says) from assessment (what it means for repayment capacity).
   - State data gaps and stale data explicitly in "Limitations".
   - Use USD billions with one decimal for large amounts (e.g. "USD 45.6bn").
3. The proposed status must follow the decision rules of the skill `early-warning-signals` and the
   bank's credit policy; mention which rule applied.
4. The memo is a **proposal** – it becomes effective only after approval by a credit officer.

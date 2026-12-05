# Module 4 – Agentic AI in Risk and Finance: Course Design (Phase 2)

Status: **draft for instructor review** (2026-12-05). Nothing in here is built yet.

## 1. Positioning

| | |
|---|---|
| Title | **Agentic AI in Risk and Finance** |
| Subtitle | *Developing a Credit Early-Warning Agent* |
| Labs | Lab 7 – Agentic AI I (3 h) · Lab 8 – Agentic AI II (3 h) · ≈ 8 h incl. self-study/coding tasks |
| Prerequisites | Python basics. Modules 1–3 are **not** required; LLM/agent basics are re-introduced briefly. |
| Use case | A bank's credit risk team monitors a portfolio of US corporate borrowers. An agent screens each borrower for **early-warning signals** (deteriorating financials, material 8-K events, insider selling, adverse news), proposes a **watchlist status** (GREEN / AMBER / RED) and drafts a **credit memo**. A credit officer approves before anything is written back. |
| Why this use case | Early-warning systems (EWS) are a regulatory expectation for banks (e.g. EBA Guidelines on loan origination and monitoring, ECB guidance on NPLs). The task is multi-step, multi-source and judgement-heavy, which is a natural fit for agents. All data comes from public sources, and the loan book is synthetic. |

### Learning objectives ("What you will learn")
- **Core agentic concepts**: tool calling, the ReAct loop, workflows vs. agents, autonomy levels, human-in-the-loop.
- **Model Context Protocol (MCP)**: architecture, connecting to public MCP servers (SEC EDGAR, Tavily) and building your own.
- **Agent Skills**: packaging domain expertise as `SKILL.md` with progressive disclosure.
- **LangGraph agents**: combining MCP tools and skills in a stateful graph with structured outputs, map-reduce over a portfolio, interrupts and checkpointing.
- **Evaluating & governing agents**: trajectory checks, LLM-as-judge, cost/latency trade-offs, security (prompt injection, least privilege) and model risk management.
- **Blueprint for building your own agentic systems.**

## 2. Architecture

```
                         ┌──────────────────────── LangGraph agent ────────────────────────┐
 credit officer ──query──►  load_portfolio ─► screen_borrower (Send, per borrower, parallel) │
                         │                     └─ ReAct sub-agent: LLM + skills + MCP tools  │
                         │                  ─► assess (structured EarlyWarningAssessment)    │
                         │                  ─► human_review (interrupt)  ─► write_back / memo│
                         └──────────────┬───────────────┬───────────────────┬────────────────┘
                                        │               │                   │
                  MCP (stdio, public)   │  MCP (HTTP, public, remote)       │  MCP (stdio, own)
                   SEC EDGAR server     │   Tavily server                   │  Loan-book server (FastMCP)
                   filings, XBRL,       │   news / adverse media            │  borrowers, exposures,
                   8-K events, insiders │                                   │  covenants, watchlist (write)
                                        │
                     Skills folder (SKILL.md, progressive disclosure):
                     credit-ratio-analysis · early-warning-signals · credit-memo
```

## 3. Repository layout

```
4_agentic/
  README.md
  agentic.ipynb               # main notebook (course material)
  agentic.slides.html         # reveal.js export
  util.py                     # get_llm_model, print_graph_propagation, MCP helpers, cache helpers
  course_design.md            # this file (remove before release, or keep as instructor notes)
  data/
    data_prep.ipynb           # how loan book + cache were created
    loan_book.csv             # synthetic portfolio (~15 real US tickers, fictitious exposures/limits/ratings)
    mcp_cache/                # recorded MCP responses → offline fallback (USE_CACHE flag)
  skills/
    credit-ratio-analysis/SKILL.md   (+ reference/thresholds.md)
    early-warning-signals/SKILL.md   (+ reference/8k_items.md)
    credit-memo/SKILL.md             (+ templates/memo_template.md)
  mcp_server/
    loan_book_server.py       # own FastMCP server
  studio/
    langgraph.json, agentic.py, requirements.txt
  img/                        # diagrams (author-style PNGs)
```

## 4. Notebook outline with timing

Lab 7 (≈ 4 h material) – foundations, tools, MCP

| # | Section | Content | Hands-on | Time |
|---|---|---|---|---|
| 1 | About this Course | Learning objectives, prerequisites (OpenAI, Tavily, LangSmith keys; `.env`; SEC user-agent) | setup check cell | 20' |
| 2 | What is Agentic AI? | LLM → RAG → workflow → agent; definitions (agent, tool, ReAct, autonomy levels); workflows vs. agents; anatomy of an agent (model, tools, context, orchestration, memory) | ❓ discussion | 40' |
| 3 | Agentic AI in Risk Management | Use-case prism (credit monitoring, KYC/AML, regulatory reporting, fraud investigation); risks & governance (hallucination, prompt injection, cost, EU AI Act, model risk management); **3.1 PoC: Credit Early-Warning Agent** (process today vs. with agent, architecture) | ❓ discussion | 30' |
| 4.1 | The loan book | Inspect synthetic portfolio with pandas, exposure concentration | 🚨 1 task | 15' |
| 4.2 | Tool calling fundamentals | Python function → tool schema; `bind_tools`; inspect `tool_calls`; **write a ReAct loop by hand** (~15 lines) to demystify frameworks | 🚨 2 tasks | 45' |
| 4.3 | Model Context Protocol | 4.3.1 Why MCP (N×M integration problem), host/client/server, tools/resources/prompts, stdio vs. streamable HTTP · 4.3.2 Connect to **SEC EDGAR MCP** and **Tavily MCP** via `langchain-mcp-adapters`, list & call tools · 4.3.3 **Build your own loan-book MCP server** with FastMCP (read tools + one write tool) · 4.3.4 MCP security: tool poisoning, prompt injection via tool output, least privilege, read vs. write tools | 🚨 3 tasks | 90' |

Lab 8 (≈ 4 h material) – skills, LangGraph agent, evaluation, provisioning

| # | Section | Content | Hands-on | Time |
|---|---|---|---|---|
| 4.4 | Agent Skills | 4.4.1 Concept: `SKILL.md`, YAML frontmatter, progressive disclosure; skills vs. tools vs. system prompts vs. MCP · 4.4.2 Walk through the 3 credit skills · 4.4.3 Load skills in LangGraph by hand (`list_skills` in system prompt + `load_skill` tool) | 🚨 write a 4th skill (e.g. "liquidity-stress") | 45' |
| 4.5 | Building the agent with LangGraph | 4.5.1 Baseline: prebuilt ReAct agent with MCP tools + skills (one borrower) · 4.5.2 Custom graph: state schema, `screen_borrower` sub-agent, `assess` with Pydantic `EarlyWarningAssessment`, map-reduce over portfolio with `Send` · 4.5.3 Human-in-the-loop: `interrupt` + checkpointer, approve/reject/override status · 4.5.4 Portfolio run & watchlist write-back | 🚨 2 tasks | 75' |
| 4.6 | Evaluating the agent | Trajectory checks (required tools called?), LLM-as-judge for memo faithfulness, cost & latency per model (cheap vs. large model comparison) | 🚨 1 task | 40' |
| 4.7 | *Bonus*: Deep Agents | Same agent in ~20 lines with `deepagents` + `SkillsMiddleware` — trade-off: convenience vs. control | – | 15' |
| 4.8 | Agent Provisioning | LangGraph Studio (graph visualisation, interrupts, traces in LangSmith), optional Streamlit watchlist dashboard | demo | 25' |

Total ≈ 8 h. ~10 coding tasks (module 1/2 style); solutions kept out of repo.

## 5. Key design choices

1. **Self-contained**: re-introduces LLM/agent basics briefly; no FAISS / annual reports from module 3. Framework continuity via LangChain/LangGraph, `get_llm_model`, `print_graph_propagation` and the same notebook style.
2. **Bottom-up didactics**: hand-written ReAct loop → prebuilt agent → custom LangGraph graph → Deep Agents. Students see what each abstraction hides.
3. **Three MCP flavours**: public local (EDGAR, stdio), public remote (Tavily, HTTP), own server (FastMCP). This covers all transports and both consumer and provider roles.
4. **Skills hand-rolled first**, then `deepagents` native support, so the concept doesn't depend on one library.
5. **Robustness**: only EDGAR tools that were tested reliable; per-tool timeouts; `USE_CACHE` fallback to recorded responses so the course runs if a public server is down or rate-limited.
6. **Governance built in**: human approval before write-back, read-only vs. write tools, cost tracking. This links to bank model-risk practice.

## 6. Open decisions for the instructor

1. Synthetic loan book with **real tickers** (fictitious exposures, clearly labelled) – OK?
2. Own MCP server gets a **write tool** (`set_watchlist_status`), only executed after human approval – OK?
3. Provisioning: **LangGraph Studio only** (as in module 3) or additionally Streamlit?
4. Include the **Deep Agents bonus** section?
5. Diagrams (`img/`): I create draft PNGs, or you create them in your usual style from my sketches?
6. Default LLM: pending model test (blocked: OpenAI credits exhausted).

## 7. Dependencies to add (pinned, verified in Phase 3)

`langchain-mcp-adapters`, `mcp[cli]` (incl. FastMCP), `sec-edgar-mcp`, `deepagents` (if bonus), plus `langgraph-prebuilt==1.0.5` pin. Check the `httpcore`/`httpcore2` conflict on a fresh install.
Licence note: `sec-edgar-mcp` is AGPL-3.0. We only run it unmodified as a separate process, so nothing in our code is affected.

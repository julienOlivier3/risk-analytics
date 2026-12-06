# Diagram sketches for `agentic.ipynb` (to be drawn by the author)

Each section names the file the notebook expects in `img/`, where it is used and a rough sketch.

**Status (2026-12-06):** diagrams 1–6 are done as interactive SVGs (`img/<name>.svg`, built by `figures/agentic.mjs`,
shown via `util.show_figure`); the sketches below document their intended content. Still to record: the two GIFs (7, 8).
Colour code suggestion (as in module 3): turquoise shades from light (LLM) to dark (agent).

---

## 1. `llm_to_agent.png` – section 2.1 "From LLMs to agents" (width 1000)

Four panels left → right, each with a user icon on the left, an arrow to the system, an answer back.

```
 [LLM]                [RAG]                    [Workflow]                      [Agent]
 user → LLM → answer   user → retrieve docs     user → step 1 → LLM decides     user → LLM ⟲ tools
                              → LLM → answer          → step 2a / 2b → answer           (loop: think → act
                                                                                        → observe) → answer
 "knows only           "fixed retrieval          "developer defines              "LLM decides which steps,
  training data"        step"                     the paths"                      in which order, how often"
 ───────────────────────── increasing autonomy / access to the outside world ─────────────────────────▶
```

## 2. `agent_anatomy.png` – section 2.2 "Anatomy of an agent" (width 900)

Central brain icon "Model (LLM)", four boxes around it:

```
                 ┌─────────────────────────┐
                 │ Context & knowledge     │  ← Agent Skills
                 └────────────┬────────────┘
 ┌───────────────┐   ┌────────┴────────┐   ┌──────────────────┐
 │ Orchestration │───│   Model (LLM)   │───│ Tools            │  ← MCP servers
 │ & memory      │   │   "brain"       │   │ "hands"          │
 └───────────────┘   └─────────────────┘   └──────────────────┘
   ← LangGraph (state, checkpoints)
```

## 3. `architecture.png` – section 3.1 "Proof of Concept" (width 1000)

```
 Credit officer ──request──▶ ┌──────────── LangGraph: Credit Early-Warning Agent ────────────┐
        ▲                    │ select borrowers ─▶ screen borrower (×12, parallel) ─▶ human   │
        └─── approve/reject ─┤                       ReAct agent: LLM + skills + tools  review │
                             │                                                     ─▶ write   │
                             └──────┬──────────────────┬──────────────────┬──────────────────┘
                                    │ MCP              │ MCP              │ MCP
                            ┌───────┴──────┐   ┌───────┴──────┐   ┌───────┴────────┐
                            │ SEC EDGAR    │   │ Tavily       │   │ Loan book      │
                            │ (public,     │   │ (public,     │   │ (own server,   │
                            │  local)      │   │  remote)     │   │  internal)     │
                            │ filings,XBRL │   │ news         │   │ read + write   │
                            └──────────────┘   └──────────────┘   └────────────────┘
  Skills folder (side box): credit-ratio-analysis · early-warning-signals · credit-memo
```

## 4. `mcp_architecture.png` – section 4.3.1 "Why MCP?" (width 1000)

Left half "Without MCP": 3 AI apps × 4 data sources with 12 crossing lines (N×M).
Right half "With MCP": the same apps, each with an MCP client, connected via a single "MCP" bar to
4 MCP servers (one per data source) → N+M connections. Label the roles **Host / Client / Server** and
the transports **stdio** (local) and **HTTP** (local or remote).

## 5. `progressive_disclosure.png` – section 4.4.1 "What are skills?" (width 900)

Three stacked layers, from small (top) to large (bottom), with "loaded …" labels:

```
 Level 1  name + description of ALL skills       always in system prompt   (~50 tokens/skill)
 Level 2  SKILL.md body                           when the skill is relevant (~1–2k tokens)
 Level 3  reference files, templates, scripts     only when instructions point to them
```
Optional: a small folder tree `early-warning-signals/ ├ SKILL.md └ reference/8k_items.md` next to it.

## 6. `ews_graph.png` – section 4.5.2 "The early-warning graph" (width 900)

```
 START → select_borrowers ──Send (map)──▶ screen_borrower  ┐
                          ──Send (map)──▶ screen_borrower  ├─(reduce)─▶ human_review ⏸ ─▶ write_back ─▶ report → END
                          ──Send (map)──▶ screen_borrower  ┘                 ▲
                                          (ReAct agent with                  credit officer
                                           MCP tools + skills,               approves / rejects
                                           returns EarlyWarningAssessment)
```

## 7. `langgraph_studio.gif` – section 4.8 (screen recording)

Record: `cd 4_agentic/studio && langgraph dev`, send "Screen Boeing and Kohl's", show the graph
running, the interrupt at `human_review`, resume with `{"BA": "approve", "KSS": "approve", "officer": "…"}`.

## 8. `cockpit.gif` – section 4.8 (screen recording)

Record: `cd 4_agentic && streamlit run agentic_streamlit.py`, click "Run screening", expand a memo,
approve/reject in "Your decision", submit, show the updated loan book and audit trail.
(Tip: `set MCP_MODE=replay` for a fast, reproducible recording.)

## Not needed from you

`background.jpg` for the title slide can be copied from `3_genai/img/`.

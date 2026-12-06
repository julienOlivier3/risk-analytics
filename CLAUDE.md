# CLAUDE.md – Applied AI in Risk & Finance

Course repository for PhD students (instructor: Julian Dörr). Each module is an independent,
hands-on course day (~8 h of material, taught as two 3-hour labs) built around one applied
Risk & Finance use case with **publicly available data**.

| Module | Folder | Use case | Core stack |
|---|---|---|---|
| 1 ML | `1_ml/` | Residual value forecasting (used cars) | pandas, scikit-learn, Streamlit, FastAPI |
| 2 NLP | `2_nlp/` | Insurance claims clustering | tf-idf, embeddings, BERTopic, Streamlit, FastAPI |
| 3 GenAI | `3_genai/` | Company Risk Agent on DAX 40 annual reports (agentic RAG) | LlamaIndex, LangChain, LangGraph, FAISS, Tavily, LangGraph Studio |
| 4 Agentic AI | `4_agentic/` (in design) | Counterparty credit risk early-warning agent (see below) | LangGraph, MCP, Agent Skills |

`0_intro/Introduction.pptx` holds the course intro and agenda; `0_intro/Projects.pptx` the take-home assignment.

## Module layout convention (mirror for every new module)

```
<n>_<name>/
  README.md            # Course Overview / Key Learning Objectives / Practical Application / Technical Setup
  <name>.ipynb         # THE course material (single main notebook)
  <name>.slides.html   # reveal.js export of the notebook (generated, see below)
  util.py              # helper functions imported by the notebook (typed, Google-style docstrings)
  data/                # data + data_prep.ipynb that documents how public data was obtained
  img/                 # images referenced in markdown cells
  <name>_streamlit.py / <name>_fastapi.py   or   studio/ (langgraph.json, <name>.py, requirements.txt)
```

## Notebook style guide (derived from ml/nlp/genai notebooks)

- Cell 0: title block `<h1> <center> … </h1> <h3> <center> subtitle </h3>` + byline linking https://juliandoerr.com, slide type `skip`.
- Then a TOC cell (vscode-jupyter-toc, numbered, `<a id='tocX_Y_'></a>` anchors in headings, minLevel 2 / maxLevel 4).
- Standard chapter arc: **1 About this Course** (What you will learn, Prerequisites) → **2 What is X?** →
  **3 Application of X in Risk Management** (incl. "A … Proof of Concept" subsection) → **4 Developing …**
  (step-by-step build, many sub-sections) → **Provisioning** (Streamlit/FastAPI or LangGraph Studio) as last section.
- Short markdown cells; key terms in **bold**; definitions as blockquotes: `> A **term** is …`.
- Images centered: `<div style="text-align: center;"><img src="img/x.png" width="900" style="height: auto;"><p><small>Image source: Author</small></p></div>`.
- Discussion prompts: `❓ … Tell us!`.
- Coding tasks for students as code cells:
  ```
  # =====================
  # 🚨 Coding Task 🚨
  # ❓/❗ <task>
  # =====================
  ```
  (solutions are kept out of the repo – `solutions.md` is gitignored).
- Every cell carries reveal.js slideshow metadata (`slide_type`: `subslide` for new slides, `fragment` for
  incremental bullets, `skip` for notebook-only content, `-`/none to continue). Tag `remove_output` hides
  outputs in the slides.
- Secrets via `python-dotenv`: `load_dotenv()` and `os.getenv("…_API_KEY")`; keys live in the root `.env` (gitignored).
  Never write key values into notebooks, scripts, or docs.
- LLM default: OpenAI `gpt-4o-mini` with `temperature=0` via `util.get_llm_model(llm_type="openai", …)`;
  Ollama is the free fallback.
- LangGraph style used in module 3: Pydantic schemas for structured output, `MessagesState`-based state with
  reducers (`operator.add`), explicit `StateGraph` with named nodes + routers, `print_graph_propagation()` to show runs.

## Slides export

See `.jupyter/README.md`. From inside the module folder:
```
jupyter nbconvert <name>.ipynb --to slides --SlidesExporter.reveal_number='c/t' --SlidesExporter.reveal_transition='slide' --SlidesExporter.reveal_theme='white' --SlidesExporter.reveal_scroll=True --SlidesExporter.reveal_width=1100 --SlidesExporter.reveal_height=950 --TagRemovePreprocessor.remove_all_outputs_tags remove_output --TagRemovePreprocessor.remove_input_tags remove_input
```
Then manually insert the title-slide `<section>` with `img/background.jpg` (template in `.jupyter/README.md`).
`remove_input` hides the code of interactive-figure cells (see below).

## Interactive figures (in progress, started 2026-12-05)

Static PNG diagrams are being replaced by interactive, hand-drawn SVGs (click = rebuild step by step,
hover = tooltip; instructor decisions: Excalidraw look, figure initially complete). Toolchain in `figures/`
(see `figures/README.md`): `node figures/ml.mjs|ml_data.mjs|ml_models.mjs` build `1_ml/img/*.svg`, `nlp.mjs` → `2_nlp/img/`,
`genai.mjs` → `3_genai/img/` (shared AI/ML/DL timeline in `timeline.mjs`); `figures/nb_embed.py` swaps the
notebook `<img>` for a hidden code cell `show_figure("<name>", width=…)` (`util.show_figure`, tag `remove_input`,
`source_hidden`) with pre-rendered output. Interactivity needs trusted outputs (JupyterLab after running the
cell, VS Code, slides); untrusted notebooks show the static SVG. Module 1: all 14 figures done (2026-12-05, awaiting
review; the three decision_tree_1-3 PNGs became one `decision_tree` figure; third-party images `rv`, `lease_contract` redrawn
with source credit in the caption). Original decision-tree leaf mean corrected 7.29 → 8.29. Keep the PNGs until the
instructor approves. Module 2: 17 figures, module 3: 9 figures done (2026-12-05, awaiting review; `show_figure` copied into
`2_nlp/util.py`, `3_genai/util.py`). Kept static: screenshots (`openai3`, `langsmith`), `langchain_llamaindex` logos,
`genai_industry` heatmap, `langgraph.svg`, GIFs. Module 4: 6 figures done (2026-12-06, `figures/agentic.mjs`, also in the
`.nbsrc` sources; `nbbuild.py` sets `source_hidden` for `remove_input` cells). Open: the two module 4 GIFs (`langgraph_studio.gif`,
`cockpit.gif`, see `4_agentic/img/SKETCHES.md`).

## Environment

- Windows 11, Python 3.12, project venv in `.venv/` (`.venv/Scripts/python.exe`). Root `requirements.txt` holds all modules' deps (pinned).
- `uv`, `node`/`npx` (v18) and Docker are available locally.
- Keys present in `.env`: `OPENAI_API_KEY`, `TAVILY_API_KEY`, `HUGGINGFACE_API_KEY`. LangGraph Studio additionally needs
  `LANGSMITH_API_KEY` in `<module>/studio/.env`.

## Module 4 – Agentic AI (work in progress)

**Build status (2026-12-05, Phase 3):** design in `4_agentic/course_design.md`. Built: `data/` (loan_book.csv, credit_policy.md,
mcp_cache/, data_prep.ipynb), `skills/` (3 skills), `mcp_server/loan_book_server.py`, `util.py`, `studio/agentic.py` +
`langgraph.json`, `agentic_streamlit.py`, `README.md`, `img/SKETCHES.md` (diagrams done as interactive SVGs; GIFs still to record). Notebook source
is authored in `.venv-agentic/_scripts/nb/*.nbsrc` and built with `.venv-agentic/_scripts/nbbuild.py` (cell header
`%% md|code <slide_type> [tags]`), executed with `.venv-agentic/_scripts/execute_nb.py` (skips `langgraph dev`/`streamlit run`).
Edit the .nbsrc parts and rebuild rather than editing the .ipynb by hand.

**Decisions (instructor-approved, 2026-12-05):**
- Use case: *Counterparty credit risk early-warning agent* on US-listed companies (SEC EDGAR). Must be teachable
  independently of module 3 (no reliance on the DAX 40 vector store); framework continuity (LangGraph, gpt-4o-mini) desired.
- Must cover: Agent Skills, MCP (consume ≥1 public MCP server), ≥1 LangGraph agent using skills + MCP tools.
- Same length as other modules (~8 h material).

**Phase 1 findings (tested live 2026-12-05 with `langchain-mcp-adapters` 0.3.2, `mcp` 1.30.0):**
- **SEC EDGAR MCP** – `sec-edgar-mcp` 1.1.0 (PyPI, AGPL-3.0, stdio, run as `python -m sec_edgar_mcp.server`,
  requires env `SEC_EDGAR_USER_AGENT="Name (email)"`, no API key). 21 tools. Reliable (6–22 s):
  `get_company_info`, `get_key_metrics` (latest XBRL values incl. custom metric list), `get_company_facts`,
  `get_recent_filings`, `analyze_8k` (8-K item codes = material events), `get_filing_sections` (10-K business/risk factors),
  `get_insider_summary`. **Hang (>100 s timeout): `get_financials`, `compare_periods`** – avoid or wrap with timeouts.
- **Tavily remote MCP** – `https://mcp.tavily.com/mcp/?tavilyApiKey=<key>` (streamable HTTP). Tools: `tavily_search`
  (supports `topic="news"`, `time_range`), `tavily_extract`, `tavily_crawl`, `tavily_map`, `tavily_research`. ~4 s per search.
- Gotcha: recent `langsmith` pulls `httpx2`/`httpcore2`, whose install overwrote `httpcore/__init__.py`
  (`AttributeError: module 'httpcore' has no attribute 'AsyncConnectionPool'`). Fix: `pip install --force-reinstall httpcore==1.0.9`;
  pin versions in requirements and test a fresh install.
- Version trap: `langgraph-prebuilt` must match `langgraph` (1.0.10 + langgraph 1.0.5 → `ImportError: ExecutionInfo`).
  Pin `langgraph-prebuilt==1.0.5` alongside `langgraph==1.0.5`.
- Dev/test venv for module 4 experiments: `.venv-agentic/` (gitignored via `.venv*`), scripts in `.venv-agentic/_scripts/`.
- Model test 2026-12-05 (same MCP agent task, script `.venv-agentic/_scripts/model_test.py`):
  gpt-4o-mini ok 18 s $0.004 (weak format adherence) · **gpt-6-luna with `reasoning_effort="none"` ok 25 s $0.005 (best
  quality/cost) → module 4 default** · gpt-5.4-mini ok $0.017 · GPT-6 models reject function tools on Chat Completions with
  default reasoning; gpt-6.2-sol does not accept `none` → needs `ChatOpenAI(use_responses_api=True)`, whose `.content` is a
  list of blocks (use `.text`). Fallback model: gpt-4o-mini.
- **Jupyter on Windows cannot start stdio MCP servers** (SelectorEventLoop → `NotImplementedError`). Local servers
  (EDGAR port 9870, loan book port 9871) therefore run as long-lived streamable-HTTP processes via
  `util.start_local_mcp_servers()`; stdio only conceptually / outside Jupyter.
- **SEC rate limiting**: many server (re)starts → each downloads `company_tickers.json` → SEC answers 429 and the EDGAR
  server returns "Company 'X' not found" for every ticker. Use one persistent server, `max_concurrency` ≤ 3, and keep
  `MCP_MODE="replay"` as classroom fallback (many students behind one university IP!). Kill orphaned servers with
  PowerShell `Get-CimInstance Win32_Process | ? CommandLine -match 'sec_edgar_mcp|loan_book_server' | Stop-Process`.
- **LangGraph dev (Studio) aborts runs on blocking I/O in async nodes** (blockbuster `BlockingError`). Keep file I/O
  out of async paths (`asyncio.to_thread`, or read once at import – see `SKILLS_PROMPT` in `studio/agentic.py`).
  The `--allow-blocking` flag is not available in all CLI versions.
- **Pin `langsmith==0.6.0`**: newer langsmith pulls `httpx2`/`httpcore2`, which can clobber `httpcore` (see above).
- Agent `recursion_limit` 80 (40 was hit occasionally by thorough runs). Structured output with GPT-6.2 Sol (Responses
  API) needs `ToolStrategy(...)` – the default ProviderStrategy enforces strict tool schemas that EDGAR tools fail.
- Verified 2026-12-05: notebook executes end to end without errors (~6.5 min, ~USD 0.15), replay mode, LangGraph dev
  run + interrupt + resume via API, Streamlit cockpit via `streamlit.testing.v1.AppTest` (`.venv-agentic/_scripts/test_streamlit.py`).
- Record/replay cache: `data/mcp_cache/<server>/{tools,responses}.json`, filled by running the graph with `MCP_MODE=record`
  (`.venv-agentic/_scripts/test_graph.py`). Failed responses (`"success": false`) are never recorded.
- Skills in LangGraph: LangChain `deepagents` has native Agent Skills support (`SkillsMiddleware`, SKILL.md with YAML
  frontmatter, progressive disclosure). Plan: build a hand-rolled skill loader first (teaching), then show deepagents.
- Cache MCP responses in `4_agentic/data/` so the course runs offline / when public servers are down.

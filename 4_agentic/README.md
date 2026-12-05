# Agentic AI in Risk and Finance

## Course Overview

The **Agentic AI in Risk and Finance** course teaches participants how to build AI agents – systems in which a Large Language Model (LLM) autonomously plans and executes multi-step tasks by using tools. This hands-on course covers the core concepts of agentic AI and the latest standards and frameworks for building agents.

## Key Learning Objectives

Participants will explore the field of agentic AI and its application in risk management. The course will cover:
- **Tool calling** and the **agent loop** (ReAct), workflows vs. agents
- The **Model Context Protocol (MCP)**: connecting agents to public MCP servers and building your own
- **Agent Skills**: packaging domain expertise for agents with progressive disclosure
- **LangGraph** agents with structured outputs, parallel execution and **human-in-the-loop**
- **Evaluating and governing agents**: trajectory checks, rule-based checks, LLM-as-a-judge, costs and security

By the end of the course, participants will be able to develop their own agentic systems using popular Python frameworks such as **LangChain**, **LangGraph** and the **MCP Python SDK**.

## Practical Application

The use case of the course is a **Credit Early-Warning Agent** for a (fictitious) bank that lends to 12 large US companies. For each borrower, the agent collects signals from SEC filings (financial figures, material events, insider filings) and recent news via MCP servers, applies the bank's credit expertise packaged as skills, proposes a watchlist status (GREEN / AMBER / RED), drafts a credit memo and asks a credit officer for approval before it updates the loan book.

The course can be taken independently of the other courses in this repository.

## Technical Setup

1. Install [Python 3.12](https://www.python.org/downloads/release/python-3120/) (or higher) on your local machine.
2. Install [Git](https://git-scm.com/downloads) on your local machine.
3. Clone the repository on your local machine using Git:
    ```
    git clone https://github.com/julienOlivier3/risk-analytics.git
    ```
4. Create a virtual environment and install required dependencies into it:
    ```
    python -m venv .venv
    ```
5. Activate the newly created virtual environment:
    - On Windows:
      ```
      .venv\Scripts\activate
      ```
    - On macOS/Linux:
      ```
      source .venv/bin/activate
      ```
6. Install all required dependencies from the root directory:
    ```
    pip install -r requirements.txt
    ```
7. Create a `.env` file in the root directory with your API keys (see section *Prerequisites* in the notebook):
    ```
    OPENAI_API_KEY = <Your OpenAI key>
    TAVILY_API_KEY = <Your Tavily key>
    SEC_EDGAR_USER_AGENT = <Your name> (<your e-mail>)
    ```
8. Open Jupyter Lab:
    ```
    jupyter lab
    ```
9. Open the notebook `agentic.ipynb` and start learning.

## Folder structure

| Path | Content |
|---|---|
| `agentic.ipynb` | Course notebook |
| `util.py` | Helper functions (LLMs, MCP incl. offline cache, skills loader, credit ratio tool, display) |
| `skills/` | Agent Skills with the bank's credit expertise |
| `mcp_server/loan_book_server.py` | Our own MCP server for the (fictitious) loan book |
| `data/` | Loan book, credit policy, recorded MCP responses (`mcp_cache/`) |
| `studio/` | The agent graph for LangGraph Studio |
| `agentic_streamlit.py` | Credit officer cockpit (Streamlit) |

> ⚠️ The Demo Bank, its loan book and its credit policy are fictitious. Borrower names refer to real US-listed companies only to retrieve their public SEC filings and news. Nothing in this course is a statement about the actual creditworthiness of these companies.

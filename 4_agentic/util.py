"""Helper functions for the course "Agentic AI in Risk and Finance".

The notebook ``agentic.ipynb`` imports from this module. Functions are grouped into
LLMs, MCP (incl. an offline cache), Agent Skills, deterministic credit tools,
cost tracking and display helpers.
"""
import asyncio
import json
import os
import re
import subprocess
import sys
import uuid
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional

import pandas as pd
from IPython.display import HTML, Markdown, display
from langchain_core.tools import BaseTool, StructuredTool, tool
from langchain_openai import ChatOpenAI

# ---------------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------------
MODULE_DIR = Path(__file__).resolve().parent
DATA_DIR = MODULE_DIR / "data"
CACHE_DIR = DATA_DIR / "mcp_cache"
SKILLS_DIR = MODULE_DIR / "skills"
LOAN_BOOK_SERVER = MODULE_DIR / "mcp_server" / "loan_book_server.py"
IMG_DIR = MODULE_DIR / "img"

# SEC asks automated clients to identify themselves via the User-Agent header.
DEFAULT_SEC_USER_AGENT = "Agentic Risk Course (course-admin@example.org)"


# =================================================================================
# Figures
# =================================================================================
def show_figure(name: str, width: int = 900, caption: str = "Image source: Author") -> None:
    """Display an interactive course figure (``img/<name>.svg``) in the notebook.

    The figures are hand-drawn SVGs with a small embedded script: a click rebuilds the figure
    step by step, hovering over an element shows an explanation.

    The output first shows the SVG as a plain ``<img>`` (static, complete picture). A small script
    then swaps it for the inline, interactive SVG. Scripts only run in trusted outputs
    (JupyterLab after executing the cell, VS Code, exported reveal.js slides); untrusted notebooks
    therefore still show the static picture instead of a broken output.

    Args:
        name: File name of the figure in ``img/`` without the ``.svg`` extension.
        width: Maximum display width in pixels.
        caption: Caption shown below the figure.
    """
    from IPython.display import HTML, display

    svg = (IMG_DIR / f"{name}.svg").read_text(encoding="utf-8")
    match = re.search(r"<script><!\[CDATA\[(.*?)\]\]></script>", svg, re.S)
    runtime = match.group(1) if match else ""
    if match:
        svg = svg.replace(match.group(0), "")
    uid = uuid.uuid4().hex[:8]   # keep ids unique if a figure is shown more than once on a page
    svg = re.sub(r'\bid="([^"]+)"', rf'id="\1-{uid}"', svg)
    svg = re.sub(r"url\(#([^)]+)\)", rf"url(#\1-{uid})", svg)
    svg = svg[svg.index("<svg"):]
    style = f"width:100%;max-width:{width}px;height:auto"
    svg_js = json.dumps(svg).replace("</", "<\\/")   # never close the surrounding <script> early
    swap = (f"(function(){{var s=document.currentScript,n=0;function go(){{"
            f"var img=(s&&s.parentNode&&s.parentNode.querySelector('img[data-ifig=\"{uid}\"]'))||"
            f"document.querySelector('img[data-ifig=\"{uid}\"]');"
            f"if(!img){{if(n++<50)setTimeout(go,100);return;}}"
            f"var d=document.createElement('div');d.innerHTML={svg_js};var el=d.querySelector('svg');"
            f"el.setAttribute('style','{style}');img.parentNode.replaceChild(el,img);{runtime}}}go();}})();")
    display(HTML(f'<div style="text-align:center"><img src="img/{name}.svg" data-ifig="{uid}" '
                 f'style="{style}" alt="{name}"/><p style="text-align:center"><small>{caption}</small></p></div>'
                 f"<script>{swap}</script>"))


# =================================================================================
# LLMs
# =================================================================================
def ollama_list() -> List[str]:
    """Return the raw output lines of ``ollama list``."""
    result = subprocess.run(["ollama", "list"], capture_output=True, text=True, check=True)
    return result.stdout.strip().split("\n")


def get_llm_model(
        llm_type: Literal["openai", "ollama"] = "openai",
        model_name: str = "gpt-6-luna",
        reasoning_effort: Optional[str] = "none",
        use_responses_api: bool = False) -> Any:
    """Load a chat model.

    Args:
        llm_type: ``"openai"`` (default) or ``"ollama"`` for free local models.
        model_name: Model identifier, e.g. ``"gpt-6-luna"``, ``"gpt-4o-mini"`` or ``"llama3.1:8b"``.
        reasoning_effort: Only for OpenAI reasoning models (GPT-5/GPT-6 family). ``"none"`` switches
            reasoning off, which GPT-6 Luna requires for tool calling via the Chat Completions API.
            Larger models such as ``gpt-6.2-sol`` need ``"low"`` or higher together with
            ``use_responses_api=True``.
        use_responses_api: Use OpenAI's Responses API instead of Chat Completions.

    Returns:
        A LangChain chat model.
    """
    if llm_type == "openai":
        kwargs: Dict[str, Any] = {"model": model_name, "api_key": os.getenv("OPENAI_API_KEY")}
        if model_name.startswith(("gpt-4", "gpt-3")):
            kwargs["temperature"] = 0.0                      # classic models: deterministic decoding
        elif reasoning_effort is not None:
            kwargs["reasoning_effort"] = reasoning_effort    # reasoning models: no temperature
        if use_responses_api:
            kwargs["use_responses_api"] = True
        model = ChatOpenAI(**kwargs)
        print(f"{model.model_name} model loaded.")
        return model

    from langchain_ollama import ChatOllama
    available = [re.split(r"\s{2,}", x)[0] for x in ollama_list()[1:]]
    if model_name not in available:
        print(f"Model '{model_name}' not found locally. Pulling it, which may take a while...")
        subprocess.run(["ollama", "pull", model_name], check=True)
    model = ChatOllama(model=model_name, temperature=0.0)
    print(f"{model.model} model loaded.")
    return model


# =================================================================================
# MCP: server configuration, tool wrapping, offline cache
# =================================================================================
LOCAL_SERVER_PORTS = {"edgar": 9870, "loan_book": 9871}


def _server_env() -> Dict[str, str]:
    return {**os.environ,
            "SEC_EDGAR_USER_AGENT": os.getenv("SEC_EDGAR_USER_AGENT", DEFAULT_SEC_USER_AGENT)}


def _server_command(server: str, transport: str = "stdio") -> List[str]:
    """Command line that starts one of the two locally running MCP servers."""
    cmd = {"edgar": [sys.executable, "-m", "sec_edgar_mcp.server"],
           "loan_book": [sys.executable, str(LOAN_BOOK_SERVER)]}[server]
    if transport == "streamable-http":
        cmd += ["--transport", "streamable-http", "--port", str(LOCAL_SERVER_PORTS[server])]
        if server == "edgar":
            cmd += ["--host", "127.0.0.1"]     # the EDGAR server has no authentication
    return cmd


def get_mcp_server_config(
        servers: tuple = ("edgar", "tavily", "loan_book"),
        local_transport: Literal["http", "stdio"] = "http") -> Dict[str, Dict[str, Any]]:
    """Return the connection settings for ``MultiServerMCPClient``.

    Three MCP servers are used in the course:

    * ``edgar``     – public SEC EDGAR MCP server, running **locally**
    * ``tavily``    – public Tavily MCP server, running **remotely**, reached via streamable HTTP
    * ``loan_book`` – our own MCP server (FastMCP), running **locally**

    Local servers are reached via HTTP by default (started with :func:`start_local_mcp_servers`).
    With ``local_transport="stdio"`` the client starts a fresh server process for each session
    instead. (stdio does not work inside Jupyter on Windows.)
    """
    config: Dict[str, Dict[str, Any]] = {
        "tavily": {
            "transport": "streamable_http",
            "url": f"https://mcp.tavily.com/mcp/?tavilyApiKey={(os.getenv('TAVILY_API_KEY') or '').strip()}",
        }
    }
    for server in ("edgar", "loan_book"):
        if local_transport == "http":
            config[server] = {"transport": "streamable_http",
                              "url": f"http://127.0.0.1:{LOCAL_SERVER_PORTS[server]}/mcp"}
        else:
            cmd = _server_command(server)
            config[server] = {"transport": "stdio", "command": cmd[0], "args": cmd[1:], "env": _server_env()}
    return {name: config[name] for name in servers}


def _port_open(port: int) -> bool:
    import socket
    with socket.socket() as s:
        s.settimeout(0.5)
        return s.connect_ex(("127.0.0.1", port)) == 0


def start_local_mcp_servers(servers: tuple = ("edgar", "loan_book"), timeout: float = 60.0) -> Dict[str, Any]:
    """Start the local MCP servers as background processes with the streamable HTTP transport.

    Servers that are already running (port in use) are not started again.

    Returns:
        A dict ``{server: subprocess.Popen}`` of the processes started by this call.
    """
    import time

    processes = {}
    for server in servers:
        port = LOCAL_SERVER_PORTS[server]
        if _port_open(port):
            print(f"MCP server '{server}' is already running on port {port}.")
            continue
        processes[server] = subprocess.Popen(
            _server_command(server, "streamable-http"), env=_server_env(),
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        start = time.time()
        while not _port_open(port):
            if processes[server].poll() is not None or time.time() - start > timeout:
                raise RuntimeError(f"MCP server '{server}' could not be started.")
            time.sleep(0.5)
        print(f"MCP server '{server}' started on http://127.0.0.1:{port}/mcp")
    return processes


def stop_local_mcp_servers(processes: Dict[str, Any]) -> None:
    """Terminate MCP server processes started with :func:`start_local_mcp_servers`."""
    for server, process in processes.items():
        process.terminate()
        print(f"MCP server '{server}' stopped.")


def _to_text(result: Any) -> str:
    """Flatten an MCP tool result (string or list of content blocks) into plain text."""
    if isinstance(result, str):
        return result
    if isinstance(result, tuple):                 # (content, artifact)
        result = result[0]
    if isinstance(result, list):
        parts = []
        for block in result:
            if isinstance(block, dict):
                parts.append(block.get("text") or json.dumps(block, default=str))
            else:
                parts.append(str(block))
        return "\n".join(parts)
    return str(result)


class MCPCache:
    """Very small record/replay cache for MCP tool calls.

    Responses are stored per server in ``data/mcp_cache/<server>/responses.json`` and tool
    definitions in ``data/mcp_cache/<server>/tools.json``. In *replay* mode the course runs
    without network access, e.g. when a public MCP server is down.
    """

    KEY_ARGS = ("accession_number", "identifier", "ticker", "url", "urls")

    def __init__(self, cache_dir: Path = CACHE_DIR):
        self.cache_dir = Path(cache_dir)
        self._responses: Dict[str, List[Dict[str, Any]]] = {}

    # --- storage -------------------------------------------------------------------
    def _file(self, server: str, name: str) -> Path:
        return self.cache_dir / server / name

    def responses(self, server: str) -> List[Dict[str, Any]]:
        if server not in self._responses:
            f = self._file(server, "responses.json")
            self._responses[server] = json.loads(f.read_text(encoding="utf-8")) if f.exists() else []
        return self._responses[server]

    def save_tools(self, server: str, tools: List[BaseTool]) -> None:
        f = self._file(server, "tools.json")
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps([{"name": t.name, "description": t.description,
                                  "args_schema": t.args_schema if isinstance(t.args_schema, dict)
                                  else t.args_schema.model_json_schema()} for t in tools],
                                indent=1), encoding="utf-8")

    def load_tools(self, server: str) -> List[Dict[str, Any]]:
        return json.loads(self._file(server, "tools.json").read_text(encoding="utf-8"))

    def record(self, server: str, tool_name: str, args: Dict[str, Any], response: str) -> None:
        entries = self.responses(server)
        entries[:] = [e for e in entries if not (e["tool"] == tool_name and e["args"] == args)]
        entries.append({"tool": tool_name, "args": args, "response": response})
        f = self._file(server, "responses.json")
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps(entries, indent=1, ensure_ascii=False), encoding="utf-8")

    # --- lookup --------------------------------------------------------------------
    def lookup(self, server: str, tool_name: str, args: Dict[str, Any]) -> Optional[str]:
        """Exact match first, then same tool + same key argument, then (for search) word overlap."""
        candidates = [e for e in self.responses(server) if e["tool"] == tool_name]
        for e in candidates:
            if e["args"] == args:
                return e["response"]
        for key in self.KEY_ARGS:
            if key in args:
                value = str(args[key]).upper()
                for e in candidates:
                    if str(e["args"].get(key, "")).upper() == value:
                        return e["response"]
        if "query" in args and candidates:
            words = set(re.findall(r"[a-z0-9]{2,}", args["query"].lower()))
            scored = [(len(words & set(re.findall(r"[a-z0-9]{2,}", e["args"].get("query", "").lower()))), e)
                      for e in candidates]
            best_score, best = max(scored, key=lambda x: x[0])
            if best_score > 0:
                return best["response"]
        return None


def wrap_mcp_tools(
        tools: List[BaseTool],
        server: str,
        mode: Literal["live", "record", "replay"] = "live",
        cache: Optional[MCPCache] = None,
        timeout: float = 60.0,
        max_chars: int = 12_000) -> List[StructuredTool]:
    """Wrap MCP tools with a timeout, plain-text output, truncation and optional caching.

    Errors and timeouts are returned to the LLM as text instead of raising, so that
    the agent can react (e.g. try another tool) rather than crash.
    """
    cache = cache or MCPCache()
    wrapped = []
    for t in tools:
        async def _run(_tool=t, **kwargs) -> str:
            if mode == "replay":   # file I/O in a thread: never block the event loop
                hit = await asyncio.to_thread(cache.lookup, server, _tool.name, kwargs)
                return hit if hit is not None else (
                    f"OFFLINE MODE: no cached response for {_tool.name}({kwargs}).")
            for attempt in range(2):                      # one retry for transient errors
                try:
                    text = _to_text(await asyncio.wait_for(_tool.ainvoke(kwargs), timeout))
                    break
                except asyncio.TimeoutError:
                    return f"ERROR: tool '{_tool.name}' timed out after {timeout:.0f}s. Try another tool."
                except Exception as e:  # noqa: BLE001 – surface any tool error to the LLM
                    if attempt == 1:
                        return f"ERROR: tool '{_tool.name}' failed: {type(e).__name__}: {str(e)[:300]}"
                    await asyncio.sleep(2)
            if len(text) > max_chars:
                text = text[:max_chars] + f"\n... [truncated {len(text) - max_chars} characters]"
            if mode == "record" and '"success": false' not in text:   # never cache failures
                await asyncio.to_thread(cache.record, server, _tool.name, kwargs, text)
            return text

        wrapped.append(StructuredTool.from_function(
            coroutine=_run, name=t.name, description=t.description, args_schema=t.args_schema))
    return wrapped


async def get_mcp_tools(
        servers: tuple = ("edgar", "tavily", "loan_book"),
        tool_names: Optional[List[str]] = None,
        mode: Literal["live", "record", "replay"] = "live",
        timeout: float = 60.0,
        local_transport: Literal["http", "stdio"] = "http") -> List[StructuredTool]:
    """Load (and wrap) tools from one or several MCP servers.

    Args:
        servers: Which servers to connect to (see :func:`get_mcp_server_config`).
        tool_names: Optional allow-list of tool names (least-privilege principle).
        mode: ``"live"`` calls the servers, ``"record"`` additionally stores responses in the
            cache, ``"replay"`` answers from the cache only (offline mode). Our own loan-book
            server is always called live.
        timeout: Per-call timeout in seconds.
        local_transport: How to reach the local servers (see :func:`get_mcp_server_config`).
    """
    from langchain_mcp_adapters.client import MultiServerMCPClient

    cache = MCPCache()
    result: List[StructuredTool] = []
    for server in servers:
        if mode == "replay" and server != "loan_book":
            raw = [StructuredTool.from_function(
                coroutine=lambda **kw: "", name=d["name"], description=d["description"],
                args_schema=d["args_schema"]) for d in await asyncio.to_thread(cache.load_tools, server)]
        else:
            client = MultiServerMCPClient(get_mcp_server_config((server,), local_transport))
            raw = await client.get_tools()
            if mode == "record":
                await asyncio.to_thread(cache.save_tools, server, raw)
        if tool_names is not None:
            raw = [t for t in raw if t.name in tool_names]
        server_mode = "live" if server == "loan_book" else mode   # own server is always local
        result += wrap_mcp_tools(raw, server, mode=server_mode, cache=cache, timeout=timeout)
    return result


# Tools of the public SEC EDGAR MCP server that proved reliable in tests (others may hang).
EDGAR_TOOLS = ["get_company_info", "get_key_metrics", "get_recent_filings", "analyze_8k",
               "get_insider_summary", "get_filing_sections"]
TAVILY_TOOLS = ["tavily_search"]
LOAN_BOOK_READ_TOOLS = ["get_portfolio", "get_borrower", "get_watchlist_history"]


# =================================================================================
# Agent Skills
# =================================================================================
def _parse_frontmatter(text: str) -> tuple[Dict[str, str], str]:
    """Split a SKILL.md file into its YAML frontmatter (simple key: value pairs) and body."""
    match = re.match(r"^---\s*\n(.*?)\n---\s*\n(.*)$", text, re.S)
    if not match:
        return {}, text
    meta = {}
    for line in match.group(1).splitlines():
        if ":" in line:
            key, value = line.split(":", 1)
            meta[key.strip()] = value.strip().strip('"')
    return meta, match.group(2)


def load_skill_catalog(skills_dir: Path = SKILLS_DIR) -> List[Dict[str, str]]:
    """Level 1 of progressive disclosure: read only name + description of every skill."""
    catalog = []
    for skill_file in sorted(Path(skills_dir).glob("*/SKILL.md")):
        meta, _ = _parse_frontmatter(skill_file.read_text(encoding="utf-8"))
        catalog.append({"name": meta.get("name", skill_file.parent.name),
                        "description": meta.get("description", ""),
                        "path": str(skill_file.parent)})
    return catalog


def skills_system_prompt(catalog: List[Dict[str, str]]) -> str:
    """Render the skill catalog as a section of the system prompt."""
    lines = ["You have access to the following skills (packaged expert know-how). "
             "Before you work on a task that matches a skill's description, call `load_skill` "
             "with its name and follow its instructions. Load reference files only when the "
             "skill tells you to.", ""]
    lines += [f"- **{s['name']}**: {s['description']}" for s in catalog]
    return "\n".join(lines)


def make_skill_tools(skills_dir: Path = SKILLS_DIR) -> List[StructuredTool]:
    """Levels 2 and 3 of progressive disclosure as tools: load a skill, read one of its files."""
    skills_dir = Path(skills_dir)

    @tool
    def load_skill(name: str) -> str:
        """Load the full instructions (SKILL.md body) of a skill by its name."""
        f = skills_dir / name / "SKILL.md"
        if not f.exists():
            return f"Unknown skill '{name}'. Available: {[p.name for p in skills_dir.iterdir() if p.is_dir()]}"
        return _parse_frontmatter(f.read_text(encoding="utf-8"))[1]

    @tool
    def read_skill_file(skill: str, file: str) -> str:
        """Read a reference or template file that a skill points to, e.g. 'reference/thresholds.md'."""
        f = (skills_dir / skill / file).resolve()
        if skills_dir.resolve() not in f.parents or not f.exists():
            return f"File '{file}' not found in skill '{skill}'."
        return f.read_text(encoding="utf-8")

    return [load_skill, read_skill_file]


# =================================================================================
# Deterministic credit tool – numbers are computed by code, not by the LLM
# =================================================================================
def _ratio(numerator: Optional[float], denominator: Optional[float]) -> Optional[float]:
    if numerator is None or denominator in (None, 0):
        return None
    return round(numerator / denominator, 2)


@tool
def calculate_credit_ratios(
        total_debt: Optional[float] = None,
        cash: Optional[float] = None,
        stockholders_equity: Optional[float] = None,
        total_assets: Optional[float] = None,
        total_liabilities: Optional[float] = None,
        current_assets: Optional[float] = None,
        current_liabilities: Optional[float] = None,
        operating_income: Optional[float] = None,
        interest_expense: Optional[float] = None,
        operating_cash_flow: Optional[float] = None) -> str:
    """Calculate standard credit ratios from financial statement figures (all in USD).

    Pass every figure you have; missing figures may be omitted. Operating income, interest
    expense and operating cash flow must refer to the SAME period.
    """
    net_debt = None if total_debt is None else total_debt - (cash or 0)
    ratios = {
        "net_debt_usd": net_debt,
        "debt_to_equity": _ratio(total_debt, stockholders_equity),
        "liabilities_to_assets": _ratio(total_liabilities, total_assets),
        "current_ratio": _ratio(current_assets, current_liabilities),
        "interest_coverage": _ratio(operating_income, abs(interest_expense) if interest_expense else None),
        "operating_cash_flow_to_debt": _ratio(operating_cash_flow, total_debt),
        "negative_equity": None if stockholders_equity is None else stockholders_equity < 0,
    }
    return json.dumps(ratios)


# =================================================================================
# Cost tracking
# =================================================================================
# USD per 1M tokens (input, output), OpenAI standard tier, as of December 2026.
PRICES = {"gpt-6-luna": (0.10, 0.50), "gpt-4o-mini": (0.15, 0.60), "gpt-5.4-mini": (0.75, 4.50),
          "gpt-6.1-terra": (1.00, 5.00), "gpt-6.2-sol": (2.00, 10.00), "gpt-6.2-astra": (8.00, 40.00)}


def usage_cost(usage: Dict[str, Dict[str, int]]) -> pd.DataFrame:
    """Turn the output of ``get_usage_metadata_callback()`` into a cost table."""
    rows = []
    for model, u in usage.items():
        base = next((p for p in PRICES if model.startswith(p)), None)
        price_in, price_out = PRICES.get(base, (float("nan"), float("nan")))
        rows.append({"model": model, "input_tokens": u.get("input_tokens", 0),
                     "output_tokens": u.get("output_tokens", 0),
                     "cost_usd": round(u.get("input_tokens", 0) / 1e6 * price_in
                                       + u.get("output_tokens", 0) / 1e6 * price_out, 4)})
    return pd.DataFrame(rows)


# =================================================================================
# Display helpers
# =================================================================================
def _short(value: Any, n: int = 300) -> str:
    text = value if isinstance(value, str) else str(value)
    return text if len(text) <= n else text[:n] + " ..."


def print_agent_trajectory(messages: List[Any]) -> None:
    """Show the steps of an agent run: tool calls, (shortened) tool results and the answer."""
    from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

    for m in messages:
        if isinstance(m, HumanMessage):
            display(HTML(f"<b>🧑 User:</b> {_short(m.content, 500)}"))
        elif isinstance(m, AIMessage) and m.tool_calls:
            for tc in m.tool_calls:
                display(HTML(f"<b>🤖 Tool call:</b> <code>{tc['name']}</code>({_short(json.dumps(tc['args']), 200)})"))
        elif isinstance(m, ToolMessage):
            display(HTML(f"<div style='margin-left:2em;color:#555'><b>🔧 Result</b> "
                         f"<code>{m.name}</code>: {_short(m.content, 250)}</div>"))
        elif isinstance(m, AIMessage):
            display(HTML("<hr><b>🤖 Answer:</b>"))
            display(Markdown(m.text if isinstance(m.content, list) else m.content))


async def print_graph_propagation(graph: Any, inputs: Any, config: Optional[Dict] = None) -> Dict:
    """Stream a LangGraph run and print which node updated which state keys.

    Returns the last update, which contains ``__interrupt__`` if the graph paused for a human.
    """
    last: Dict = {}
    step = 0
    async for update in graph.astream(inputs, config=config, stream_mode="updates"):
        for node, values in update.items():
            step += 1
            if node == "__interrupt__":
                display(HTML(f"<b>{step}.</b> ⏸️ <b>Interrupt</b> – waiting for human input"))
                continue
            parts = [f"&nbsp;&nbsp;&nbsp;<b>{k}:</b> {_short(v, 200)}" for k, v in (values or {}).items()]
            display(HTML(f"<div style='margin-bottom:6px'><b>{step}.</b> Node: <code>{node}</code><br>"
                         + "<br>".join(parts) + "</div>"))
        last = update
    return last

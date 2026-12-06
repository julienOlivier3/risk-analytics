// Interactive figures for module 4 (Agentic AI).  Run:  node figures/agentic.mjs
import path from "node:path";
import { fileURLToPath } from "node:url";
import { C, arrow, box, figure, g, hit, line, linearPath, resetSeed, rpath, text } from "./lib.mjs";
import { dbIcon, globe, person, robot } from "./icons.mjs";

const OUT = path.join(path.dirname(fileURLToPath(import.meta.url)), "..", "4_agentic", "img");
// colour scale of the notebook (LLM → RAG → workflow → agent), light to dark
const COL = { llm: "#58e4d4", rag: "#20b49c", wf: "#086c5c", agent: "#08241c" };
const COURSE = { fill: "#fff3bf", stroke: "#f08c00" };   // "used in this course" badges
const GREY = "#495057";

/** Box with centred (multi-line) label. */
function nb(x, y, w, h, label, { fill = "#fff", ink = C.ink, font = "hand", size = 20, r = 14, stroke = C.ink, sw = 2 } = {}) {
  const n = label.split("\n").length, lh = 1.2;
  return box(x, y, w, h, r, fill, { strokeWidth: sw, stroke }) +
    text(x + w / 2, y + h / 2 - (n - 1) * size * lh / 2 + size * 0.35, label, { font, size, anchor: "middle", fill: ink, lh });
}
const scaled = (svg, x, y, s) => `<g transform="translate(${x},${y}) scale(${s})">${svg}</g>`;   // static inner group only
const pill = (x, y, w, h, label, o = {}) => nb(x, y, w, h, label, { r: h / 2, fill: COURSE.fill, stroke: COURSE.stroke, font: "title", size: 19, ...o });
function pauseIcon(cx, cy, r = 16, col = C.ink) {
  return `<circle cx="${cx}" cy="${cy}" r="${r}" fill="#fff" stroke="${col}" stroke-width="2"/>` +
    `<rect x="${cx - r * 0.38}" y="${cy - r * 0.45}" width="${r * 0.25}" height="${r * 0.9}" rx="1" fill="${col}"/>` +
    `<rect x="${cx + r * 0.13}" y="${cy - r * 0.45}" width="${r * 0.25}" height="${r * 0.9}" rx="1" fill="${col}"/>`;
}
function docIcon(x, y, s = 1, col = C.ink) {   // page with folded corner, ≈ 22 × 28
  const k = v => v * s;
  return `<path d="M${x},${y} H${x + k(15)} L${x + k(22)},${y + k(7)} V${y + k(28)} H${x} Z M${x + k(15)},${y} V${y + k(7)} H${x + k(22)}" fill="#fff" stroke="${col}" stroke-width="1.6" stroke-linejoin="round"/>` +
    [11, 16, 21].map(d => `<path d="M${x + k(4)},${y + k(d)} H${x + k(18)}" stroke="${col}" stroke-width="1.2"/>`).join("");
}
function graphIcon(x, y, s = 1, col = "#fff") {   // three connected nodes
  const k = v => v * s;
  return `<g stroke="${col}" stroke-width="2.4" fill="none"><path d="M${x + k(8)},${y + k(26)} L${x + k(30)},${y + k(6)} L${x + k(52)},${y + k(26)} M${x + k(8)},${y + k(26)} H${x + k(52)}"/>` +
    `<circle cx="${x + k(8)}" cy="${y + k(26)}" r="${k(6)}" fill="${col}"/><circle cx="${x + k(30)}" cy="${y + k(6)}" r="${k(6)}" fill="${col}"/><circle cx="${x + k(52)}" cy="${y + k(26)}" r="${k(6)}" fill="${col}"/></g>`;
}
function bookIcon(x, y, s = 1, col = C.ink) {   // open book ≈ 50 × 30
  const k = v => v * s;
  return `<g fill="#fff" stroke="${col}" stroke-width="2" stroke-linejoin="round"><path d="M${x + k(25)},${y + k(4)} Q${x + k(12)},${y - k(2)} ${x},${y + k(2)} V${y + k(28)} Q${x + k(12)},${y + k(24)} ${x + k(25)},${y + k(30)} Z"/>` +
    `<path d="M${x + k(25)},${y + k(4)} Q${x + k(38)},${y - k(2)} ${x + k(50)},${y + k(2)} V${y + k(28)} Q${x + k(38)},${y + k(24)} ${x + k(25)},${y + k(30)} Z"/></g>`;
}

// =====================================================================================
// llm_to_agent: LLM → RAG → workflow → agent
// =====================================================================================
function llmToAgent() {
  resetSeed(701);
  const P = [ // [label, colour, ink, caption, tip]
    ["LLM", COL.llm, C.ink, "knows only its\ntraining data", "A plain **LLM** answers from the knowledge acquired during **training** – no access to current or internal information."],
    ["RAG", COL.rag, "#fff", "fixed retrieval step\nbefore the LLM", "**RAG** retrieves relevant documents and passes them to the LLM as context. The retrieval step is **hard-coded**."],
    ["Workflow", COL.wf, "#fff", "the developer\ndefines the paths", "In a **workflow**, the LLM is embedded in **predefined steps**; it may pick a branch, but the developer defines the possible paths."],
    ["Agent", COL.agent, "#fff", "the LLM decides which steps,\nin which order, how often", "An **agent** decides itself **which steps** to take, in which order and how often: think → act (tool call) → observe → think again …"],
  ];
  const body = [];
  P.forEach(([label, col, ink, caption, tip], i) => {
    const x0 = 15 + i * 395, cx = x0 + 187.5, step = i + 1;
    const flow = [];
    const A = (x1, y1, x2, y2, o = {}) => arrow(x1, y1, x2, y2, { head: 12, width: 2, ...o });
    if (i === 0) flow.push(nb(cx - 80, 300, 160, 80, "LLM", { fill: col, font: "title", size: 24 }), dbIcon(cx + 48, 312, "clock", 0.9),
      A(cx, 155, cx, 292), A(cx, 384, cx, 522));
    if (i === 1) flow.push(nb(cx - 90, 200, 180, 80, "Retrieve\ndocuments"), dbIcon(cx + 58, 210, "lock", 0.8),
      nb(cx - 80, 350, 160, 80, "LLM", { fill: col, ink, font: "title", size: 24 }),
      A(cx, 155, cx, 192), A(cx, 285, cx, 342), A(cx, 434, cx, 522));
    if (i === 2) flow.push(nb(cx - 80, 185, 160, 50, "Step 1"), A(cx, 155, cx, 177), A(cx, 239, cx, 256),
      rpath(`M${cx},262 L${cx + 40},300 L${cx},338 L${cx - 40},300 Z`, { fill: col, fillStyle: "solid", strokeWidth: 2, roughness: 0.6 }),
      text(cx, 306, "LLM", { font: "title", size: 16, anchor: "middle", fill: "#fff" }),
      text(cx + 50, 290, "which\npath?", { size: 16, fill: GREY }),
      nb(cx - 160, 390, 130, 56, "Step 2a"), nb(cx + 30, 390, 130, 56, "Step 2b"),
      A(cx - 40, 300, cx - 95, 382), A(cx + 40, 300, cx + 95, 382), A(cx - 95, 450, cx - 35, 522), A(cx + 95, 450, cx + 35, 522));
    if (i === 3) flow.push(nb(cx - 130, 300, 120, 80, "LLM", { fill: col, ink, font: "title", size: 24 }),
      box(cx + 45, 300, 120, 80, 14, "#fff", { strokeWidth: 2 }), text(cx + 105, 330, "Tools", { font: "title", size: 20, anchor: "middle" }),
      dbIcon(cx + 72, 346, "", 0.8), globe(cx + 128, 356, 11),
      A(cx - 6, 318, cx + 41, 318, { bend: -18 }), text(cx + 17, 296, "act", { size: 17, anchor: "middle" }),
      A(cx + 41, 362, cx - 6, 362, { bend: -18 }), text(cx + 17, 402, "observe", { size: 17, anchor: "middle" }),
      A(cx - 132, 358, cx - 132, 322, { bend: -36, head: 10 }), text(cx - 150, 296, "think", { size: 17, anchor: "middle" }),
      text(cx + 105, 450, "loop until\nsolved", { size: 16, anchor: "middle", fill: GREY }),
      A(cx - 40, 155, cx - 70, 292), A(cx - 70, 384, cx - 30, 522));
    body.push(g({ step, anim: "fade", tip },
      box(x0, 15, 375, 665, 18, "#fff", { strokeWidth: 1.6, stroke: "#ced4da" }),
      box(x0, 15, 375, 60, 14, col, { strokeWidth: 1.6, stroke: col }),
      text(cx, 55, label, { font: "title", size: 28, anchor: "middle", fill: ink }), hit(x0, 15, 375, 665)));
    body.push(g({ step, anim: "pop", style: "--delay:.25s" },
      scaled(person(0, 0), x0 + 14, 96, 0.55), nb(cx - 70, 95, 140, 56, "Query"),
      nb(cx - 70, 526, 140, 56, "Answer"), scaled(robot(0, 0), cx + 82, 528, 0.7), ...flow));
    body.push(g({ step, anim: "fade", style: "--delay:.6s" }, text(cx, 625, caption, { size: 19, anchor: "middle", fill: GREY, lh: 1.25 })));
  });
  const y = 748;
  body.push(g({ step: 5, anim: "growx", style: `--origin:30px ${y}px;--dur:1.2s`, tip: "From left to right, the LLM gets **more autonomy** (who decides the next step?) and **more access to the outside world** (documents, tools, the internet)." },
    `<defs><linearGradient id="autonomy" x1="0" x2="1" y1="0" y2="0"><stop offset="0" stop-color="${COL.llm}"/><stop offset=".35" stop-color="${COL.rag}"/><stop offset=".7" stop-color="${COL.wf}"/><stop offset="1" stop-color="${COL.agent}"/></linearGradient></defs>`,
    `<path d="M30,${y - 20} L1525,${y - 20} L1525,${y - 38} L1585,${y} L1525,${y + 38} L1525,${y + 20} L30,${y + 20} Z" fill="url(#autonomy)"/>`,
    rpath(`M30,${y - 20} L1525,${y - 20} L1525,${y - 38} L1585,${y} L1525,${y + 38} L1525,${y + 20} L30,${y + 20} Z`, { strokeWidth: 2, roughness: 0.6 }),
    text(800, y + 8, "increasing autonomy and access to the outside world", { font: "title", size: 22, anchor: "middle", fill: "#fff" }), hit(30, y - 40, 1560, 80)));
  figure({ name: "llm_to_agent", w: 1600, h: 800, outDir: OUT, title: "From LLMs to agents",
    desc: "Four stages: plain LLM, RAG, workflow and agent – with increasing autonomy and access to the outside world.", body: body.join("\n") });
}

// =====================================================================================
// agent_anatomy: model, tools, context & knowledge, orchestration & memory
// =====================================================================================
function agentAnatomy() {
  resetSeed(711);
  const body = [
    g({ step: 1, anim: "pop", tip: "The **model** (an LLM) reasons about the task and decides what to do next – the agent's **brain**." },
      nb(500, 220, 300, 140, "", { fill: COL.agent, sw: 2.4 }),
      text(650, 282, "Model (LLM)", { font: "title", size: 32, anchor: "middle", fill: "#fff" }),
      text(650, 322, "the “brain”", { size: 22, anchor: "middle", fill: COL.llm }), hit(500, 220, 300, 140)),
    g({ step: 2, anim: "draw", style: "--dur:.4s" }, line(800, 290, 930, 290, { strokeWidth: 2.4 })),
    g({ step: 2, anim: "pop", style: "--delay:.3s", tip: "**Tools** are the actions the agent can take (query a database, search the web, write a record) – its **hands**." },
      nb(930, 220, 330, 140, "", { fill: COL.rag, sw: 2.4 }), text(1060, 280, "Tools", { font: "title", size: 32, anchor: "middle", fill: "#fff" }),
      text(1060, 320, "the “hands”", { size: 22, anchor: "middle", fill: "#fff" }), hit(930, 220, 330, 140)),
    g({ step: 2, anim: "pop", style: "--delay:.7s", tip: "In this course, the tools come from **MCP servers**: SEC EDGAR, Tavily and our own loan-book server." },
      arrow(1095, 418, 1095, 368, { head: 12 }), pill(1000, 420, 190, 50, "MCP servers"), hit(1000, 420, 190, 50)),
    g({ step: 3, anim: "draw", style: "--dur:.4s" }, line(650, 130, 650, 220, { strokeWidth: 2.4 })),
    g({ step: 3, anim: "pop", style: "--delay:.3s", tip: "**Context & knowledge**: instructions and domain expertise the agent needs to act competently (e.g. the bank's credit policy)." },
      nb(450, 30, 400, 100, "", { fill: COL.llm, sw: 2.4 }), text(650, 74, "Context & knowledge", { font: "title", size: 26, anchor: "middle" }),
      text(650, 106, "instructions, domain expertise", { size: 18, anchor: "middle" }), bookIcon(470, 40, 0.8), hit(450, 30, 400, 100)),
    g({ step: 3, anim: "pop", style: "--delay:.7s", tip: "In this course, expertise comes as **Agent Skills**: folders with a SKILL.md that the agent loads only when relevant." },
      arrow(888, 80, 856, 80, { head: 12 }), pill(890, 55, 190, 50, "Agent Skills"), hit(890, 55, 190, 50)),
    g({ step: 4, anim: "draw", style: "--dur:.4s" }, line(370, 290, 500, 290, { strokeWidth: 2.4 })),
    g({ step: 4, anim: "pop", style: "--delay:.3s", tip: "**Orchestration & memory**: the control flow, the state carried from step to step, and checkpoints to pause and resume (e.g. for human approval)." },
      nb(40, 220, 330, 140, "", { fill: COL.wf, sw: 2.4 }), text(205, 268, "Orchestration\n& memory", { font: "title", size: 26, anchor: "middle", fill: "#fff", lh: 1.2 }),
      text(205, 342, "control flow, state", { size: 18, anchor: "middle", fill: "#fff" }), graphIcon(54, 232, 0.6), hit(40, 220, 330, 140)),
    g({ step: 4, anim: "pop", style: "--delay:.7s", tip: "In this course, orchestration is done with **LangGraph**: an explicit graph with state, checkpoints and interrupts." },
      arrow(205, 418, 205, 368, { head: 12 }), pill(110, 420, 190, 50, "LangGraph"),
      text(205, 500, "state, checkpoints,\nhuman-in-the-loop", { size: 17, anchor: "middle", fill: GREY }), hit(110, 420, 190, 100)),
    g({ step: 5, anim: "fade", tip: "The highlighted technologies are the three building blocks you will use in this course." },
      `<rect x="520" y="478" width="56" height="26" rx="13" fill="${COURSE.fill}" stroke="${COURSE.stroke}" stroke-width="2"/>`,
      text(588, 498, "= used in this course", { size: 20 }), hit(515, 470, 300, 40)),
  ];
  figure({ name: "agent_anatomy", w: 1300, h: 540, outDir: OUT, title: "Anatomy of an agent",
    desc: "An agent consists of a model, tools, context and knowledge, and orchestration and memory – here implemented with MCP servers, Agent Skills and LangGraph.", body: body.join("\n") });
}

// =====================================================================================
// architecture: the Credit Early-Warning Agent
// =====================================================================================
function architecture() {
  resetSeed(721);
  const srv = (x, title, sub, lines, icon, tip, step, d) => g({ step, anim: "pop", tip, style: `--delay:${d}s` },
    nb(x, 500, 250, 170, "", { fill: "#fff", sw: 2 }), text(x + 20, 540, title, { font: "title", size: 22 }),
    text(x + 20, 570, sub, { size: 17, fill: GREY }), text(x + 20, 608, lines, { size: 18, lh: 1.25 }), icon, hit(x, 500, 250, 170));
  const conn = (x, label, step, d) => g({ step, anim: "draw", style: `--delay:${d}s;--dur:.4s` },
    line(x, 402, x, 498, { strokeWidth: 2 }), pill(x - 34, 432, 68, 34, "MCP", { size: 15, fill: "#fff", stroke: COL.wf, ink: COL.wf }),
    label ? text(x + 44, 455, label, { size: 17, fill: GREY }) : "");
  const body = [
    g({ step: 1, anim: "fade", tip: "The **credit officer** asks the agent to screen the portfolio." },
      person(20, 140), text(65, 268, "Credit\nofficer", { size: 20, anchor: "middle" }), hit(15, 135, 110, 175)),
    g({ step: 1, anim: "draw", style: "--delay:.3s;--dur:.5s" }, arrow(118, 205, 292, 205, { head: 14 }), text(205, 193, "request", { size: 18, anchor: "middle" })),
    g({ step: 1, anim: "fade", style: "--delay:.5s", tip: "A **LangGraph** graph orchestrates the screening: select the borrowers, screen them in parallel, ask a human, write back." },
      box(300, 80, 1160, 320, 22, "#f8f9fa", { strokeWidth: 2.2, stroke: COL.wf }),
      text(330, 120, "LangGraph  ·  Credit Early-Warning Agent", { font: "title", size: 22, fill: COL.wf }), hit(300, 80, 1160, 60)),
    g({ step: 1, anim: "pop", style: "--delay:.8s", tip: "Select the borrowers to screen from the **loan book**." }, nb(340, 160, 170, 100, "select\nborrowers"), hit(340, 160, 170, 100)),
    g({ step: 1, anim: "pop", style: "--delay:1.1s", tip: "One **ReAct agent** per borrower (12 in parallel): it calls MCP tools, follows the skills and returns an early-warning assessment with a draft memo." },
      box(585, 176, 260, 100, 14, COL.wf, { strokeWidth: 2 }), box(577, 168, 260, 100, 14, "#18977f", { strokeWidth: 2 }),
      nb(569, 160, 260, 100, "screen borrower\n× 12, in parallel", { fill: COL.rag, ink: "#fff" }),
      text(705, 318, "ReAct agent: LLM + skills + tools", { size: 18, anchor: "middle", fill: GREY }), hit(569, 160, 280, 170)),
    g({ step: 1, anim: "pop", style: "--delay:1.4s", tip: "**Human-in-the-loop**: the graph pauses (interrupt) until the credit officer approves or rejects each proposal." },
      nb(905, 160, 170, 100, "human\nreview", { fill: COURSE.fill }), pauseIcon(1072, 162, 16), hit(905, 145, 185, 115)),
    g({ step: 1, anim: "pop", style: "--delay:1.7s", tip: "Approved watchlist changes are **written back** to the loan book; a portfolio report summarises the run." },
      nb(1150, 160, 170, 100, "write back\n& report"), hit(1150, 160, 170, 100)),
    g({ step: 1, anim: "draw", style: "--delay:1s;--dur:.6s" }, arrow(512, 210, 562, 210, { head: 12 }), arrow(852, 210, 899, 210, { head: 12 }), arrow(1078, 210, 1144, 210, { head: 12 })),
    conn(525, "", 2, 0), conn(845, "", 2, 0.2), conn(1235, "read + write", 2, 0.4),
    srv(400, "SEC EDGAR", "public · runs locally", "filings, XBRL financials,\n8-K events, insiders", dbIcon(610, 520, "", 0.9),
      "**SEC EDGAR MCP server** (open source): company filings, XBRL financial data, 8-K material events, insider transactions.", 2, 0.3),
    srv(720, "Tavily", "public · remote", "web & news search", globe(940, 532, 14),
      "**Tavily remote MCP server**: web and news search – recent events not (yet) in filings.", 2, 0.5),
    srv(1110, "Loan book", "own server · internal", "exposures, ratings,\ncovenants, watchlist", dbIcon(1320, 520, "lock", 0.9),
      "Our **own MCP server** for the bank's internal loan book: read borrower data, write watchlist decisions.", 2, 0.7),
    g({ step: 3, anim: "pop", tip: "Three **Agent Skills** encode the bank's credit expertise. The agent loads them only when needed." },
      nb(30, 500, 320, 170, "", { fill: COURSE.fill, stroke: COURSE.stroke }), text(50, 540, "Agent Skills", { font: "title", size: 22 }),
      ...["credit-ratio-analysis", "early-warning-signals", "credit-memo"].map((s, i) => docIcon(52, 556 + i * 36, 0.8) + text(80, 576 + i * 36, s, { size: 18 })),
      hit(30, 500, 320, 170)),
    g({ step: 3, anim: "draw", style: "--delay:.3s;--dur:.7s" }, arrow(250, 495, 590, 268, { bend: -70, head: 12, color: COURSE.stroke })),
    g({ step: 3, anim: "fade", style: "--delay:.8s" }, text(40, 485, "loaded on demand", { size: 17, fill: COURSE.stroke })),
    g({ step: 4, anim: "draw", style: "--dur:1s", tip: "The credit officer receives the memos and **approves or rejects** each proposed watchlist change." },
      linearPath([[90, 132], [90, 40], [990, 40], [990, 150]], { strokeWidth: 2.2, stroke: COURSE.stroke }),
      arrow(990, 120, 990, 150, { head: 12, color: COURSE.stroke }), arrow(90, 70, 90, 132, { head: 12, color: COURSE.stroke }),
      text(540, 30, "memos for review  ·  approve / reject", { size: 19, anchor: "middle", fill: COURSE.stroke }), hit(80, 15, 920, 40)),
  ];
  figure({ name: "architecture", w: 1480, h: 690, outDir: OUT, title: "Architecture of the Credit Early-Warning Agent",
    desc: "A LangGraph graph screens 12 borrowers with ReAct agents that use three MCP servers (SEC EDGAR, Tavily, loan book) and three Agent Skills, and pauses for a credit officer's approval.", body: body.join("\n") });
}

// =====================================================================================
// mcp_architecture: N × M integrations vs. N + M with MCP
// =====================================================================================
function mcpArchitecture() {
  resetSeed(731);
  const AY = [130, 280, 430], SY = [100, 215, 330, 445];
  const apps = ["Chatbot", "IDE assistant", "Credit agent"], srcs = ["SEC EDGAR", "News search", "Loan book", "File system"];
  const icons = [(x, y) => dbIcon(x, y - 2, "", 0.75), (x, y) => globe(x + 9, y + 8, 11), (x, y) => dbIcon(x, y - 2, "lock", 0.75), (x, y) => docIcon(x, y - 6, 0.75)];
  const body = [
    g({ step: 1, anim: "fade" }, text(355, 45, "Without MCP", { font: "title", size: 30, anchor: "middle" }), text(1110, 45, "With MCP", { font: "title", size: 30, anchor: "middle" }),
      `<path d="M720,20 V610" stroke="${C.grey}" stroke-width="1.5" stroke-dasharray="6 8"/>`),
    ...apps.map((a, i) => g({ step: 1, anim: "pop", style: `--delay:${i * 0.1}s`, tip: "**AI applications** (chatbots, IDE assistants, agents) that need data and tools." },
      nb(60, AY[i], 180, 64, a, { fill: COL.llm }), hit(60, AY[i], 180, 64))),
    ...srcs.map((s, j) => g({ step: 1, anim: "pop", style: `--delay:${0.3 + j * 0.1}s`, tip: "**Data sources and tools**: each has its own API." },
      nb(470, SY[j], 200, 60, ""), text(488, SY[j] + 38, s, { size: 18 }), icons[j](640, SY[j] + 18), hit(470, SY[j], 200, 60))),
    g({ step: 2, anim: "draw", style: "--dur:1.2s", tip: "Without a standard, **every app needs its own integration for every source**: N × M custom connectors to build and maintain." },
      ...AY.flatMap(ay => SY.map(sy => line(242, ay + 32, 468, sy + 30, { stroke: C.red, strokeWidth: 1.6, roughness: 0.8 }))), hit(242, 100, 226, 400)),
    g({ step: 2, anim: "fade", style: "--delay:1s" }, text(355, 600, "N × M = 3 × 4 = 12 integrations", { size: 24, anchor: "middle", fill: C.red })),
    ...apps.map((a, i) => g({ step: 3, anim: "pop", style: `--delay:${i * 0.1}s`, tip: "The **host** (the AI application) contains one **MCP client** per connected server." },
      nb(760, AY[i], 230, 64, "", { fill: COL.llm }), text(770, AY[i] + 39, a, { size: 18 }),
      nb(905, AY[i] + 10, 78, 44, "client", { fill: COL.wf, ink: "#fff", size: 16, r: 10, sw: 1.6 }), hit(760, AY[i], 230, 64))),
    ...srcs.map((s, j) => g({ step: 3, anim: "pop", style: `--delay:${0.3 + j * 0.1}s`, tip: "An **MCP server** wraps one data source or tool behind the standard protocol – written once, usable by every MCP host." },
      nb(1180, SY[j], 270, 60, "", { fill: "#fff" }), nb(1180, SY[j], 84, 60, "server", { fill: COL.rag, ink: "#fff", size: 16, r: 12 }),
      text(1276, SY[j] + 38, s, { size: 18 }), hit(1180, SY[j], 270, 60))),
    g({ step: 4, anim: "pop", tip: "**MCP** (Model Context Protocol): one open standard between AI apps and tools/data – like USB-C for AI applications." },
      box(1060, 95, 50, 420, 14, COL.agent, { strokeWidth: 2 }),
      text(1093, 305, "MCP", { font: "title", size: 26, anchor: "middle", fill: "#fff", extra: 'transform="rotate(-90 1093 305)"' }), hit(1060, 95, 50, 420)),
    g({ step: 4, anim: "draw", style: "--delay:.3s;--dur:.6s" }, ...AY.map(ay => line(985, ay + 32, 1058, ay + 32, { strokeWidth: 2, stroke: COL.wf })),
      ...SY.map(sy => line(1112, sy + 30, 1178, sy + 30, { strokeWidth: 2, stroke: COL.wf }))),
    g({ step: 4, anim: "fade", style: "--delay:.8s" }, text(1110, 600, "N + M = 3 + 4 = 7 connections", { size: 24, anchor: "middle", fill: COL.wf })),
    g({ step: 5, anim: "fade", tip: "**Roles**: the *host* is the AI app, each *client* holds a 1:1 connection to a *server*, which exposes tools, resources and prompts." },
      text(830, 105, "Host", { font: "title", size: 20, anchor: "middle", fill: COL.wf }), text(944, 105, "Client", { font: "title", size: 20, anchor: "middle", fill: COL.wf }),
      text(1315, 88, "Server", { font: "title", size: 20, anchor: "middle", fill: COL.wf }), hit(780, 80, 560, 30)),
    g({ step: 5, anim: "fade", style: "--delay:.3s", tip: "**Transports**: *stdio* – the host starts the server as a local process; *streamable HTTP* – the server runs as a (local or remote) web service." },
      text(1110, 556, "transport: stdio (local) or streamable HTTP (local / remote)", { size: 18, anchor: "middle", fill: GREY }), hit(850, 535, 520, 30)),
  ];
  figure({ name: "mcp_architecture", w: 1500, h: 620, outDir: OUT, title: "Why MCP?",
    desc: "Without MCP every AI app needs a custom integration per data source (N × M). With MCP, apps contain MCP clients and data sources are wrapped by MCP servers (N + M).", body: body.join("\n") });
}

// =====================================================================================
// progressive_disclosure: how skills are loaded
// =====================================================================================
function progressiveDisclosure() {
  resetSeed(741);
  const L = [ // [y, h, w, fill, ink, title, what, when, tokens, tip]
    [40, 100, 380, COL.llm, C.ink, "Level 1", "name + description\nof ALL skills", "always in the system prompt", "~50 tokens per skill",
      "**Level 1 – metadata**: the name and description (YAML frontmatter) of every skill are always in the system prompt, so the agent knows which skills exist."],
    [165, 115, 560, COL.rag, "#fff", "Level 2", "SKILL.md body\n(instructions)", "when the skill is relevant", "~1–2k tokens",
      "**Level 2 – instructions**: when a task matches a description, the agent loads the full SKILL.md body."],
    [305, 130, 740, COL.wf, "#fff", "Level 3", "reference files, templates, scripts", "only when the instructions\npoint to them", "as needed",
      "**Level 3 – resources**: reference files, templates and scripts are read only when the instructions refer to them – unlimited knowledge without filling the context window."],
  ];
  const body = L.map(([y, h, w, fill, ink, title, what, when, tokens, tip], i) => g({ step: i + 1, anim: "pop", tip },
    nb(420 - w / 2, y, w, h, "", { fill, sw: 2.2 }), text(420, y + 32, title, { font: "title", size: 22, fill: ink, anchor: "middle" }),
    text(420, y + (what.includes("\n") ? 64 : 80), what, { size: 21, anchor: "middle", fill: ink, lh: 1.15 }),
    line(420 + w / 2 + 8, y + h / 2, 815, y + h / 2, { strokeWidth: 1.4, stroke: C.grey }),
    text(825, y + h / 2 - 4 - (when.split("\n").length - 1) * 11, when, { font: "title", size: 19, lh: 1.15 }),
    text(825, y + h / 2 + 22 + (when.split("\n").length - 1) * 11, tokens, { size: 18, fill: GREY }), hit(420 - w / 2, y, 700, h)));
  const T = [ // [indent, label, level colour]
    [0, "early-warning-signals/", null], [1, "SKILL.md", null], [2, "name + description", COL.llm], [2, "instructions", COL.rag],
    [1, "reference/", null], [2, "8k_items.md", COL.wf]];
  body.push(g({ step: 4, anim: "fade", tip: "A skill is a **folder**: SKILL.md (YAML frontmatter + instructions) plus optional reference files, templates and scripts." },
    box(1105, 50, 285, 300, 16, "#f8f9fa", { strokeWidth: 1.8 }), text(1125, 88, "A skill folder", { font: "title", size: 20 }),
    ...T.map(([ind, s, col], k) => {
      const x = 1130 + ind * 26, y = 132 + k * 38;
      return (ind ? `<path d="M${x - 16},${y - 30} V${y - 6} H${x - 4}" stroke="${C.grey}" stroke-width="1.4" fill="none"/>` : "") +
        (col ? `<rect x="${x}" y="${y - 14}" width="14" height="14" rx="3" fill="${col}" stroke="${C.ink}" stroke-width="1"/>` : "") +
        text(x + (col ? 22 : 0), y, s, { size: 18, fill: col ? GREY : C.ink });
    }), hit(1105, 50, 285, 300)));
  figure({ name: "progressive_disclosure", w: 1400, h: 450, outDir: OUT, title: "Progressive disclosure of Agent Skills",
    desc: "Level 1: names and descriptions of all skills are always loaded; level 2: the SKILL.md body when relevant; level 3: reference files only when needed.", body: body.join("\n") });
}

// =====================================================================================
// ews_graph: the early-warning LangGraph graph
// =====================================================================================
function ewsGraph() {
  resetSeed(751);
  const node = (x, y, w, label, o = {}) => nb(x, y, w, 60, label, { font: "title", size: 18, r: 14, ...o });
  const term = (x, label) => nb(x, 196, label === "START" ? 92 : 80, 48, label, { font: "title", size: 15, r: 24, fill: "#e9ecef", sw: 1.6 });
  const SC = [110, 220, 330];
  const A = (x1, y1, x2, y2, o = {}) => arrow(x1, y1, x2, y2, { head: 12, width: 2, ...o });
  const body = [
    g({ step: 1, anim: "pop", tip: "**select_borrowers** reads the loan book (via the loan-book MCP server) and picks the borrowers to screen." },
      term(20, "START"), A(114, 220, 166, 220), node(172, 190, 200, "select_borrowers"), hit(20, 190, 352, 60)),
    g({ step: 2, anim: "draw", style: "--dur:.6s", tip: "**Send (map)**: one parallel *screen_borrower* run per borrower." },
      ...SC.map(cy => A(374, 220, 512, cy)), text(430, 128, "Send", { size: 17, anchor: "middle", fill: GREY }), text(442, 318, "(map)", { size: 17, anchor: "middle", fill: GREY }), hit(374, 100, 140, 240)),
    ...SC.map((cy, i) => g({ step: 2, anim: "pop", style: `--delay:${0.4 + i * 0.15}s`, tip: "**screen_borrower**: a ReAct agent with the MCP tools and skills; returns an *EarlyWarningAssessment* (status, signals, memo)." },
      node(520, cy - 30, 210, i === 1 ? "screen_borrower" : "screen_borrower", { fill: COL.rag, ink: "#fff" }), hit(520, cy - 30, 210, 60))),
    g({ step: 2, anim: "fade", style: "--delay:.9s" }, text(625, 400, "ReAct agent with MCP tools + skills,\nreturns an EarlyWarningAssessment", { size: 17, anchor: "middle", fill: GREY, lh: 1.3 })),
    g({ step: 3, anim: "draw", style: "--dur:.6s", tip: "**Reduce**: the assessments of all borrowers are collected in the graph state (list reducer)." },
      ...SC.map(cy => A(732, cy, 846, 220)), text(805, 116, "(reduce)", { size: 17, anchor: "middle", fill: GREY }), hit(732, 100, 114, 240)),
    g({ step: 3, anim: "pop", style: "--delay:.4s", tip: "**human_review** calls *interrupt()*: the graph pauses (checkpoint) until the credit officer has decided." },
      node(852, 190, 190, "human_review", { fill: COURSE.fill }), pauseIcon(1040, 190, 16), hit(852, 172, 210, 78)),
    g({ step: 4, anim: "fade", tip: "The **credit officer** approves or rejects each proposed watchlist change; the graph then resumes." },
      person(902, 390), text(947, 515, "credit officer", { size: 18, anchor: "middle" }), A(947, 382, 947, 258),
      text(962, 330, "approves /\nrejects", { size: 17, fill: COURSE.stroke }), hit(900, 255, 140, 270)),
    g({ step: 5, anim: "pop", tip: "**write_back** writes the approved decisions to the loan book; **report** summarises the run for the portfolio." },
      A(1044, 220, 1094, 220), node(1100, 190, 160, "write_back"), A(1262, 220, 1302, 220), node(1308, 190, 110, "report"),
      A(1420, 220, 1460, 220), term(1466, "END"), hit(1044, 190, 510, 60)),
  ];
  figure({ name: "ews_graph", w: 1560, h: 530, outDir: OUT, title: "The early-warning graph",
    desc: "START, select_borrowers, parallel screen_borrower runs (Send), human_review with interrupt, write_back, report, END.", body: body.join("\n") });
}

llmToAgent();
agentAnatomy();
architecture();
mcpArchitecture();
progressiveDisclosure();
ewsGraph();

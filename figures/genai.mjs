// Interactive figures for module 3 (GenAI).  Run:  node figures/genai.mjs
import path from "node:path";
import { fileURLToPath } from "node:url";
import { C, arrow, box, circle, curve, ellipse, figure, g, hit, line, linearPath, resetSeed, rpath, text } from "./lib.mjs";
import { dbIcon, globe, person, robot } from "./icons.mjs";
import { aiMlDl } from "./timeline.mjs";

const OUT = path.join(path.dirname(fileURLToPath(import.meta.url)), "..", "3_genai", "img");
const GREYF = "#f1f3f5", PINK = "#ffc9c9";

// =====================================================================================
// genai_impact: waterfall of AI's economic potential (data: McKinsey 2023)
// =====================================================================================
function genaiImpact() {
  resetSeed(601);
  const Y = v => 590 - v * 17, BW = 130;
  const B = [ // [x, from (mid), to (mid), low, high, label, total?, step, tip]
    [70, 0, 14.35, 11.0, 17.7, "Advanced analytics,\ntraditional machine\nlearning, and deep\nlearning", true, 1,
      "**Traditional AI and analytics**: $11.0–17.7 trillion per year of economic potential."],
    [320, 14.35, 17.85, 2.6, 4.4, "New generative\nAI use cases", false, 2,
      "**New generative AI use cases** add $2.6–4.4 trillion: **~15–40 %** on top of traditional AI."],
    [570, 0, 17.85, 13.6, 22.1, "Total use\ncase-driven\npotential", true, 3, "**Use-case-driven potential**: $13.6–22.1 trillion."],
    [820, 14.35, 21.35, 6.1, 7.9, "All worker productivity\nenabled by generative\nAI, including in use\ncases", false, 4,
      "**Worker productivity** enabled by generative AI (e.g. assistants for knowledge workers): $6.1–7.9 trillion, **~35–70 %** more.\nIt **includes** the new use cases (hatched overlap), so the bar starts below the previous total and the grand total is less than the plain sum."],
    [1070, 0, 21.35, 17.1, 25.6, "Total AI\neconomic\npotential", true, 5, "**Total AI economic potential**: $17.1–25.6 trillion per year."],
  ];
  const body = [
    g({ step: 1, anim: "fade" }, text(20, 40, "AI’s potential impact on the global economy, $ trillion", { font: "title", size: 26 }),
      line(20, Y(0), 1225, Y(0), { strokeWidth: 1.4, stroke: C.grey, roughness: 0.3 })),
  ];
  B.forEach(([x, a, b, lo, hi, label, total, step, tip], i) => {
    const fill = total ? "#062b24" : C.ml;
    body.push(g({ step, anim: total ? "growy" : "pop", tip, style: total ? `--origin:${x}px ${Y(0)}px;--dur:1s` : "" },
      box(x, Y(b), BW, Y(a) - Y(b), 4, fill, { strokeWidth: 1.6, stroke: fill }),
      total ? text(x + BW / 2, Y(b) - 14, `${lo.toFixed(1)}–${hi.toFixed(1)}`, { font: "title", size: 22, anchor: "middle" })
        : text(x + BW / 2, (Y(i === 3 ? 17.85 : a) + Y(b)) / 2 + 8, `${lo}–${hi}`, { font: "title", size: 22, anchor: "middle", fill: "#fff" }),
      hit(x, Y(b) - 40, BW, Y(a) - Y(b) + 40)));
    if (i === 3) body.push(g({ step, anim: "fade", style: "--delay:.4s",
      tip: "**Overlap**: worker productivity includes the productivity gains of the new generative AI use cases (≈ 2.6–4.4) – counted only once in the total." },
      `<defs><pattern id="overlapHatch" width="10" height="10" patternUnits="userSpaceOnUse" patternTransform="rotate(45)"><rect width="10" height="10" fill="${C.ml}"/><path d="M0,0 V10" stroke="#fff" stroke-width="4" opacity=".6"/></pattern></defs>`,
      `<rect x="${x + 3}" y="${Y(17.85)}" width="${BW - 6}" height="${Y(14.35) - Y(17.85) - 3}" fill="url(#overlapHatch)"/>`,
      text(x + BW + 10, Y(16.6), "overlap:\nuse cases\nincluded", { size: 15, fill: "#495057", lh: 1.15 }), hit(x, Y(17.85), BW + 100, Y(14.35) - Y(17.85))));
    body.push(g({ step, anim: "fade" }, text(x + BW / 2, Y(0) + 32, label, { size: 19, anchor: "middle", fill: "#495057", lh: 1.2 })));
    if (i < B.length - 1) body.push(g({ step: step + 1, anim: "fade" },
      `<path d="M${x + BW},${Y(b)} H${B[i + 1][0]}" stroke="${C.grey}" stroke-width="1.2" stroke-dasharray="4 4"/>`));
    if (!total) body.push(g({ step, anim: "fade", style: "--delay:.5s" },
      curve([[x - 8, Y(b)], [x - 30, (Y(a) + Y(b)) / 2], [x - 8, Y(a) + 20]], { stroke: C.grey, strokeWidth: 1.6 }),
      text(x, Y(a) + 60, i === 1 ? "~15–40%" : "~35–70%", { size: 36, fill: C.red }),
      text(x, Y(a) + 92, "incremental\neconomic impact", { size: 20, lh: 1.2 })));
  });
  figure({ name: "genai_impact", w: 1240, h: 720, outDir: OUT, title: "AI's potential impact on the global economy",
    desc: "Traditional AI 11.0–17.7, plus generative AI use cases 2.6–4.4 and worker productivity 6.1–7.9: total 17.1–25.6 trillion dollars.", body: body.join("\n") });
}

// =====================================================================================
// genai_use_cases: use-case prism (after Gartner)
// =====================================================================================
function genaiUseCases() {
  resetSeed(611);
  const H = 170;
  const dia = (cx, cy) => `M${cx},${cy - H} L${cx + H},${cy} L${cx},${cy + H} L${cx - H},${cy} Z`;
  const Q = [ // [cx, cy, label, fill, ink, tip]
    [775, 440, "Likely\nwins", "#04594b", "#fff", "**Likely wins**: high business value **and** high feasibility – start here."],
    [598, 617, "Calculated\nrisks", C.ml, "#fff", "**Calculated risks**: high business value, but harder to implement (data, regulation, model risk)."],
    [952, 617, "Marginal\ngains", C.ml, "#fff", "**Marginal gains**: easy to implement, but limited business value."],
    [775, 794, "Selective\nexceptions", C.ai, "#fff", "**Selective exceptions**: low value and low feasibility – only in special cases."],
  ];
  const U = [ // [n, pin x, y, label, label x, y, line end y, tip]
    [1, 482, 582, "Risk Assessment\nand Fraud Detection", 485, 330, 392, "**Risk assessment & fraud detection**: simulate new fraud patterns and generate synthetic fraud scenarios to train detection models."],
    [2, 525, 645, "Personalized\nFinancial Advisor", 525, 1120, 1090, "**Personalized financial advisor**: advice and product suggestions tailored to each customer's profile, goals and market conditions."],
    [3, 625, 533, "Synthetic\nCredit Data", 620, 1010, 975, "**Synthetic credit data**: realistic, privacy-preserving datasets for model training, testing and scenario analysis."],
    [4, 695, 430, "Legal/Compliance\nAssistant", 700, 30, 95, "**Legal / regulation / compliance assistant**: drafts, summarises and files regulatory and legal documents."],
    [5, 867, 512, "Internal\nKnowledge Bot", 880, 165, 232, "**Internal knowledge bot**: answers employee questions and summarises internal documents – like the Risk Agent built in this course."],
    [6, 917, 450, "AI Frontline\nCopilot", 1110, 300, 345, "**AI frontline copilot / customer support**: 24/7 conversational support that escalates complex issues."],
  ];
  const lbl = (x, y, s, rot) => text(x, y, s, { size: 22, anchor: "middle", extra: `transform="rotate(${rot} ${x} ${y})"` });
  const body = [
    g({ step: 1, anim: "draw", style: "--dur:1.2s", tip: "Use cases are rated by **business value** (left) and **feasibility** (right)." },
      rpath("M57,974 L775,256 L1493,974 Z", { strokeWidth: 2.4, roughness: 0.7 })),   // 90° apex: sides parallel to the squares, 10 px away
    g({ step: 1, anim: "fade", style: "--delay:.8s" }, text(370, 840, "Business Value", { font: "title", size: 32, anchor: "middle" }), text(1180, 840, "Feasibility", { font: "title", size: 32, anchor: "middle" })),
    ...Q.map(([cx, cy, label, fill, ink, tip], i) => g({ step: 2, anim: "pop", tip, style: `--delay:${i * 0.15}s` },
      rpath(dia(cx, cy), { fill, fillStyle: "solid", strokeWidth: 2, roughness: 0.6 }),
      text(cx, cy - 8, label, { font: "title", size: 34, anchor: "middle", fill: ink, lh: 1.25 }))),
    g({ step: 2, anim: "fade", style: "--delay:.7s" }, lbl(490, 708, "High", 45), lbl(640, 858, "Medium", 45), text(775, 1004, "Low", { size: 22, anchor: "middle" }),
      lbl(900, 860, "Medium", -45), lbl(1058, 705, "High", -45)),
  ];
  U.forEach(([n, px, py, label, lx, ly, ey, tip]) => {
    const ex = n === 6 ? lx - 60 : px;
    const step = n <= 3 ? 3 : 4, d = ((n - 1) % 3) * 0.25;
    body.push(g({ step, anim: "fade", style: `--delay:${d}s`, tip },
      `<path d="M${px},${py} L${ex},${ey}" stroke="${C.red}" stroke-width="2" stroke-dasharray="2 5" stroke-linecap="round"/>`,
      text(lx, ly, label, { size: 26, fill: C.red, anchor: "middle", lh: 1.2 }),
      g({ step, anim: "pop", style: `--delay:${d + 0.2}s` }, `<circle cx="${px}" cy="${py}" r="24" fill="${PINK}" stroke="${C.red}" stroke-width="2"/>`,
        text(px, py + 7, String(n), { size: 20, fill: C.red, anchor: "middle" })),
      hit(lx - 110, ly - 30, 220, 70), hit(px - 25, py - 25, 50, 50)));
  });
  figure({ name: "genai_use_cases", w: 1530, h: 1180, outDir: OUT, title: "Use-case prism for generative AI in banking",
    desc: "Six banking use cases placed by business value and feasibility: likely wins, calculated risks, marginal gains and selective exceptions.", body: body.join("\n") });
}

// =====================================================================================
// LLM only → RAG → agentic RAG
// =====================================================================================
const nodeBox = (x, y, label, { w = 160, h = 100, fill = "#fff", ink = C.ink, icon = "" } = {}) =>
  box(x, y, w, h, 18, fill, { strokeWidth: 2.2 }) + text(x + w / 2, y + h / 2 + 7 - (label.split("\n").length - 1) * 12, label, { size: 22, anchor: "middle", fill: ink, lh: 1.15 }) + icon;

const TIP = {
  query: "**User query**, e.g. *'What are the main climate risks for Siemens?'*",
  llmOnly: "The **LLM** answers from its **training data** only – no recent or company-specific knowledge → risk of **hallucination**.",
  vdb: "**Vector database**: embeddings of annual-report chunks. The query embedding is compared with them (similarity search).",
  chunks: "The **top-k most similar chunks** of the annual reports are retrieved …",
  llmRag: "… and added to the prompt as **context**: the LLM answers **grounded** in the annual reports.",
  decide: "The **agent** (an LLM) decides: does the retrieved context answer the question?",
  web: "If not, it **calls a web-search tool** (Tavily) to retrieve up-to-date information from the internet.",
  llm2: "The LLM writes the final answer from all collected context.",
  answer: "**Answer** to the user.",
};
/** One flow (mode: llm | rag | agentic) at offset (ox, 0); steps = { query, retrieve, llm, web, answer }. */
function flow(mode, ox, S) {
  const X = v => ox + v;
  const rag = mode !== "llm", ag = mode === "agentic";
  const yLLM = rag ? (ag ? 640 : 600) : 345, yAns = ag ? 1160 : rag ? 860 : 600;
  const out = [
    g({ step: S.query, anim: "pop", tip: TIP.query }, person(X(30), 80), nodeBox(X(150), 95, "Query"), hit(X(25), 75, 290, 130)),
    g({ step: S.llm, anim: "draw", style: "--dur:.5s" }, arrow(X(230), 205, X(230), yLLM - 12, { head: 14 })),
    g({ step: S.llm, anim: "pop", style: "--delay:.4s", tip: rag ? (ag ? TIP.decide : TIP.llmRag) : TIP.llmOnly },
      nodeBox(X(150), yLLM, "LLM", { icon: dbIcon(X(276), yLLM + 12, "clock") }), hit(X(150), yLLM, 160, 100)),
  ];
  if (rag) out.push(
    g({ step: S.retrieve, anim: "draw", style: "--dur:.4s" }, arrow(X(325), 145, X(430), 145, { head: 14 })),
    g({ step: S.retrieve, anim: "pop", style: "--delay:.3s", tip: TIP.vdb }, nodeBox(X(440), 95, "Vector\ndatabase"), hit(X(440), 95, 160, 100)),
    g({ step: S.retrieve, anim: "draw", style: "--delay:.6s;--dur:.4s" }, arrow(X(520), 205, X(520), 318, { head: 14 })),
    g({ step: S.retrieve, anim: "pop", style: "--delay:.9s", tip: TIP.chunks },
      box(X(424), 346, 172, 104, 18, C.dl, { strokeWidth: 2 }), box(X(432), 338, 172, 104, 18, "#0ca678", { strokeWidth: 2 }),
      nodeBox(X(440), 330, "Relevant\nchunks from\nannual reports", { w: 172, h: 104, fill: C.ai, icon: dbIcon(X(578), 342, "lock", 0.9) }), hit(X(424), 330, 190, 125)),
    g({ step: S.llm, anim: "draw", style: "--dur:.6s" }, curve([[X(520), 465], [X(505), yLLM - 20], [X(330), yLLM + 45]], { strokeWidth: 2.2 }),
      arrow(X(345), yLLM + 47, X(325), yLLM + 46, { head: 14 })));
  if (ag) out.push(
    g({ step: S.llm, anim: "fade", style: "--delay:.6s" }, text(X(182), 792, "Relevant context\nfound?", { size: 20, anchor: "end", lh: 1.2 })),
    g({ step: S.llm, anim: "pop", style: "--delay:.8s", tip: TIP.decide },
      line(X(230), 742, X(230), 760, { strokeWidth: 2 }), rpath(`M${X(230)},760 L${X(265)},800 L${X(230)},840 L${X(195)},800 Z`, { strokeWidth: 2, fill: "#fff", fillStyle: "solid" }), hit(X(190), 755, 80, 90)),
    g({ step: S.web, anim: "fade", tip: TIP.web }, text(X(300), 795, "No", { size: 20 }), arrow(X(332), 800, X(428), 800, { head: 13 }),
      nodeBox(X(440), 752, "Context\nretrieval from\ninternet", { w: 172, h: 100, fill: C.dl, ink: "#fff", icon: globe(X(588), 772, 13, "#fff") }),
      curve([[X(526), 860], [X(510), 975], [X(330), 990]], { strokeWidth: 2.2 }), arrow(X(345), 990, X(325), 990, { head: 14 }), hit(X(290), 752, 330, 110)),
    g({ step: S.answer, anim: "fade", tip: TIP.llm2 }, text(X(242), 872, "Yes", { size: 20 }), arrow(X(230), 845, X(230), 928, { head: 12 }),
      nodeBox(X(150), 940, "LLM"), hit(X(150), 940, 160, 100)));
  const kb = [["clock", "Historical training data"], ...(rag ? [["lock", "Proprietary data"]] : []), ...(ag ? [["globe", "Information from Internet"]] : [])];
  const ky = yAns - 70;
  out.push(
    g({ step: S.answer, anim: "draw", style: "--dur:.5s" }, arrow(X(230), (ag ? 1052 : yLLM + 112), X(230), yAns - 12, { head: 14 })),
    g({ step: S.answer, anim: "pop", style: "--delay:.4s", tip: TIP.answer }, nodeBox(X(150), yAns, "Answer"), robot(X(330), yAns + 20),
      `<path d="M${X(312)},${yAns + 95} Q${X(335)},${yAns + 102} ${X(350)},${yAns + 88}" stroke="${C.ink}" stroke-width="1.4" fill="none"/>`, hit(X(150), yAns, 260, 110)),
    g({ step: S.answer, anim: "fade", style: "--delay:.7s", tip: rag ? (ag ? "Knowledge base of the **agentic RAG**: training data + annual reports + the internet (when needed)." : "Knowledge base of the **RAG** chatbot: training data **plus** the (proprietary) annual reports.") : "Knowledge base of the plain **LLM** chatbot: only what it learned during training (with a cut-off date)." },
      linearPath([[X(410), yAns + 60], [X(430), yAns + 60], [X(430), ky - 6], [X(450), ky - 6]], { strokeWidth: 1.4 }),
      text(X(455), ky - 45, "Knowledge base:", { font: "title", size: 22 }),
      ...kb.map(([ic, s], i) => dbIcon(X(462), ky - 16 + i * 34, ic, 0.9) + text(X(494), ky + i * 34, s, { size: 19 })),
      ...kb.slice(1).map((_, i) => `<path d="M${X(430)},${ky + 28 + i * 34} H${X(450)}" stroke="${C.ink}" stroke-width="1.4"/>`),
      hit(X(440), ky - 75, 330, 40 + kb.length * 34)));
  return out;
}
function ragFigures() {
  resetSeed(621);
  figure({ name: "llm", w: 780, h: 720, outDir: OUT, title: "LLM only",
    desc: "A chatbot based on an LLM only answers from its historical training data.",
    body: [text(390, 40, "LLM only", { font: "title", size: 30, anchor: "middle" }), ...flow("llm", 0, { query: 1, llm: 2, answer: 3 })].join("\n") });
  resetSeed(622);
  figure({ name: "rag", w: 800, h: 980, outDir: OUT, title: "Retrieval augmented generation (RAG)",
    desc: "RAG: the query retrieves relevant annual-report chunks from a vector database, which the LLM uses as context.",
    body: [text(400, 40, "RAG", { font: "title", size: 30, anchor: "middle" }), ...flow("rag", 0, { query: 1, retrieve: 2, llm: 3, answer: 4 })].join("\n") });
  resetSeed(623);
  figure({ name: "agentic_rag", w: 800, h: 1290, outDir: OUT, title: "Agentic RAG",
    desc: "Agentic RAG: if the retrieved context is not sufficient, the agent searches the internet before answering.",
    body: [text(400, 40, "Agentic RAG", { font: "title", size: 30, anchor: "middle" }), ...flow("agentic", 0, { query: 1, retrieve: 2, llm: 3, web: 4, answer: 5 })].join("\n") });
  // all three + the trade-off wedges
  resetSeed(624);
  const wedge = (y, wide, label, tip) => g({ step: 4, anim: "fade", tip, style: wide === "left" ? "" : "--delay:.4s" },
    rpath(wide === "left" ? `M270,${y - 48} L2010,${y - 8} L2010,${y - 24} L2060,${y} L2010,${y + 24} L2010,${y + 8} L270,${y + 48} Z`
      : `M270,${y - 10} L2010,${y - 44} L2010,${y - 54} L2060,${y} L2010,${y + 54} L2010,${y + 44} L270,${y + 10} Z`, { strokeWidth: 2.2, roughness: 0.6 }),
    text(wide === "left" ? 400 : 1940, y + 12, label, { size: 34, anchor: wide === "left" ? "start" : "end" }),
    text(225, y + 10, wide === "left" ? "+" : "−", { size: 30, anchor: "middle" }), text(2105, y + 10, wide === "left" ? "−" : "+", { size: 30, anchor: "middle" }), hit(250, y - 55, 1830, 110));
  const body = [
    ...[["LLM only", 390], ["RAG", 1220], ["Agentic RAG", 2050]].map(([s, x], i) => g({ step: i + 1, anim: "fade" }, text(x, 40, s, { font: "title", size: 30, anchor: "middle" }))),
    ...flow("llm", 0, { query: 1, llm: 1, answer: 1 }), ...flow("rag", 830, { query: 2, retrieve: 2, llm: 2, answer: 2 }),
    ...flow("agentic", 1660, { query: 3, retrieve: 3, llm: 3, web: 3, answer: 3 }),
    wedge(1390, "left", "Hallucinations", "**Hallucinations decrease** from left to right: answers are grounded in retrieved sources."),
    wedge(1540, "right", "Domain / up-to-date knowledge", "**Domain and up-to-date knowledge increase**: proprietary documents (RAG), then the internet (agentic RAG)."),
  ];
  figure({ name: "llm_rag_agentic_rag", w: 2460, h: 1620, outDir: OUT, title: "LLM vs. RAG vs. agentic RAG",
    desc: "Three chatbot architectures side by side: hallucinations decrease and domain knowledge increases from LLM only to RAG to agentic RAG.", body: body.join("\n") });
}

// =====================================================================================
// vector_store and vector_embeddings
// =====================================================================================
const CHUNKS = [["Revenues of €3bn in financial yea …", "[ 1.3 -3.2 1.1 … 2.2 -0.4 0.1 ]"], ["Investments in climate change …", "[ 2.1 -1.8 -1.9 … 2.6 -2.1 0.4 ]"],
  ["Luisa Ernero appointed to CEO …", "[ 0.1 -0.8 -2.9 … 3.7 1.1 -0.4 ]"]];
function bigDb(cx, y, w, h) {   // database cylinder (3 disks), top centre (cx, y)
  const rx = w / 2, ry = w * 0.12, dh = (h - ry * 2) / 3;
  const disk = i => `<path d="M${cx - rx},${y + ry + i * dh} a${rx},${ry} 0 0 0 ${w},0 v${dh - 10} a${rx},${ry} 0 0 1 ${-w},0 Z" fill="${C.ink}"/>`;
  return `<ellipse cx="${cx}" cy="${y + ry}" rx="${rx}" ry="${ry}" fill="${C.ink}"/>` + disk(0) + disk(1) + disk(2);
}
function storeRows(x, y, s, step, d0 = 0) {
  return CHUNKS.map(([t, v], i) => {
    const yy = y + (i === 2 ? 3 : i) * 38 * s;
    return g({ step, anim: "fade", style: `--delay:${d0 + i * 0.2}s`, tip: `Chunk *${t.replace(" …", "…")}* stored with its embedding.` },
      box(x, yy, 270 * s, 30 * s, 6, "#fff", { strokeWidth: 1.6 }), text(x + 6 * s, yy + 21 * s, t, { font: "title", size: 15 * s }),
      box(x + 276 * s, yy, 270 * s, 30 * s, 6, "#fff", { strokeWidth: 1.6, stroke: C.dl }), text(x + 282 * s, yy + 21 * s, v, { font: "title", size: 15 * s, fill: C.dl }),
      hit(x, yy, 546 * s, 30 * s));
  }).concat([g({ step, anim: "fade", style: `--delay:${d0 + 0.4}s` }, text(x + 130 * s, y + 92 * s, "⋮", { size: 22 * s, anchor: "middle" }))]);
}
function vectorStore() {
  resetSeed(631);
  const body = [
    ...storeRows(10, 140, 1, 1),
    g({ step: 2, anim: "move", style: "--from:translate(0,60px)", tip: "The **vector store** keeps every chunk together with its embedding and finds the chunks most similar to a query embedding (e.g. FAISS)." },
      bigDb(755, 30, 250, 340)),
  ];
  figure({ name: "vector_store", w: 900, h: 400, outDir: OUT, title: "Vector store",
    desc: "A vector store holds text chunks of the annual reports with their vector embeddings.", body: body.join("\n") });
}
function vectorEmbeddings() {
  resetSeed(641);
  const panel = (x, w, title, step, tip, h = 320) => g({ step, anim: "fade", tip },
    text(x + w / 2, title.includes("\n") ? -2 : 22, title, { font: "title", size: 20, anchor: "middle", lh: 1.15 }), box(x, 52, w, h, 24, "#fff", { strokeWidth: 1.8 }), hit(x, 52, w, h));
  const page = (x, y, k) => [rpath(`M${x},${y} H${x + 90} V${y + 120} H${x} Z`, { fill: "#fff", fillStyle: "solid", strokeWidth: 1.6, roughness: 0.5 }),
    text(x + 45, y + 22, "Annual Report", { font: "title", size: 10, anchor: "middle" }),
    ...[0, 1, 2, 3, 4, 5].map(i => `<rect x="${x + 10}" y="${y + 36 + i * 13}" width="${70 - (i * 17 + k * 9) % 30}" height="5" rx="2" fill="${[2, 3].includes(i) ? C.ai : "#ced4da"}"/>`)].join("");
  const vecs = ["[ 0.1 -0.8 -2.9 … 3.7 1.1 -0.4 ]", "[ 1.3 -3.2 1.1 … 2.2 -0.4 0.1 ]", "[ 2.1 -1.8 -1.9 … 2.6 -2.1 0.4 ]"];
  const body = ['<svg y="26" overflow="visible">',
    panel(10, 305, "Documents", 1, "**Documents**: DAX 40 annual reports (PDF), split into **chunks** of a few sentences."),
    g({ step: 1, anim: "pop", style: "--delay:.3s" }, page(40, 110, 0), page(110, 125, 1), page(180, 140, 2)),
    g({ step: 1, anim: "fade", style: "--delay:.6s" }, text(162, 340, "chunks (highlighted)", { size: 16, fill: C.ml, anchor: "middle" })),
    g({ step: 2, anim: "draw", style: "--dur:.4s" }, arrow(328, 218, 395, 218, { head: 12 })),
    panel(407, 92, "Embedding\nModel", 2, "**Embedding model** (e.g. an open sentence-transformer from Hugging Face) turns each chunk into a vector."),
    g({ step: 2, anim: "pop", style: "--delay:.3s" },
      ...[[430, [160, 200, 240, 280]], [453, [180, 220, 260]], [476, [160, 200, 240, 280]]].flatMap(([cx, ys], c, arr) => ys.map(cy => `<circle cx="${cx}" cy="${cy}" r="7" fill="${C.ai}" stroke="${C.dl}" stroke-width="1.5"/>`))),
    g({ step: 3, anim: "draw", style: "--dur:.4s" }, arrow(510, 218, 575, 218, { head: 12 })),
    panel(585, 175, "Vector\nEmbeddings", 3, "**Vector embeddings**: one dense vector (e.g. 384 or 1,536 numbers) per chunk."),
    ...[...Array(8)].map((_, i) => g({ step: 3, anim: "pop", style: `--delay:${0.2 + i * 0.08}s` },
      box(598, 78 + i * 34 + (i > 3 ? 22 : 0), 150, 24, 4, "#fff", { stroke: C.dl, strokeWidth: 1.4 }),
      text(673, 95 + i * 34 + (i > 3 ? 22 : 0), vecs[i % 3], { font: "title", size: 9.5, fill: C.dl, anchor: "middle" }))),
    g({ step: 3, anim: "fade" }, text(673, 233, "⋮", { size: 16, anchor: "middle" })),
    g({ step: 4, anim: "draw", style: "--dur:.4s" }, arrow(775, 218, 850, 218, { head: 12 })),
    panel(860, 365, "Vector Store", 4, "**Vector store**: chunks + embeddings, searchable by similarity."),
    ...storeRows(879, 72, 0.6, 4, 0.2),
    g({ step: 4, anim: "move", style: "--from:translate(0,40px);--delay:.6s" }, bigDb(1042, 180, 150, 175)),
  '</svg>'];
  figure({ name: "vector_embeddings", w: 1240, h: 412, outDir: OUT, title: "From documents to a vector store",
    desc: "Annual reports are chunked, embedded by an embedding model and stored with their vectors in a vector store.", body: body.join("\n") });
}

aiMlDl({ name: "ai_ml_dl_nlp_genai", outDir: OUT, nlp: true, genai: true });
genaiImpact();
genaiUseCases();
ragFigures();
vectorStore();
vectorEmbeddings();

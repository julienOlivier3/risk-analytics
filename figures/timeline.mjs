// AI ⊃ ML ⊃ DL timeline, shared by modules 1–3 (options: NLP band on top, GenAI box inside DL).
import { C, arrow, box, circle, ellipse, figure, g, hit, line, resetSeed, rpath, text } from "./lib.mjs";

// =====================================================================================
// 1) AI ⊃ ML ⊃ DL on a timeline
// =====================================================================================
function king(x, yb, s, stroke, fill) {
  const P = (pts) => pts.replace(/(-?\d+(?:\.\d+)?),(-?\d+(?:\.\d+)?)/g, (_, a, b) => `${(x + a * s).toFixed(1)},${(yb + b * s).toFixed(1)}`);
  const o = { stroke, strokeWidth: 2.6, fill, fillStyle: "solid", roughness: 0.6 };
  return [
    rpath(P("M-40,0 L40,0 L40,-12 Q40,-20 30,-22 L22,-26 L-22,-26 L-30,-22 Q-40,-20 -40,-12 Z"), o),            // base
    rpath(P("M-22,-26 Q-12,-60 -13,-100 L13,-100 Q12,-60 22,-26 Z"), o),                                     // body
    rpath(P("M-27,-100 L27,-100 L22,-113 L-22,-113 Z"), o),                                                    // collar
    rpath(P("M-20,-113 Q-34,-136 -14,-150 L14,-150 Q34,-136 20,-113 Z"), o),                                  // crown
    rpath(P("M-4,-150 L-4,-160 L-12,-160 L-12,-168 L-4,-168 L-4,-178 L4,-178 L4,-168 L12,-168 L12,-160 L4,-160 L4,-150 Z"), o),  // cross
  ].join("");
}
const envelope = (x, y, w, h, stroke, fill = "none") =>
  rpath(`M${x},${y} H${x + w} V${y + h} H${x} Z`, { stroke, strokeWidth: 3, fill, fillStyle: "solid", roughness: 0.6 }) +
  rpath(`M${x + 3},${y + 3} L${x + w / 2},${y + h * 0.58} L${x + w - 3},${y + 3}`, { stroke, strokeWidth: 3, roughness: 0.6 });

/**
 * AI ⊃ ML ⊃ DL on a timeline.
 * @param {object} o  name/outDir of the SVG; nlp: add the NLP band on top (module 2+); genai: add Generative AI inside DL (module 3)
 */
export function aiMlDl({ name, outDir, nlp = false, genai = false }) {
  resetSeed(11);
  const R = genai ? 1600 : 1235;   // right edge of the boxes
  // genai: 10-year steps until 2020, then 1-year steps – the axis itself shows the pace of generative AI
  const YS = 110;                   // px per year after 2020 (genai) – as wide as a whole decade before
  const X = yr => (genai && yr > 2020) ? 863 + (yr - 2020) * YS : 58 + (yr - 1950) * 11.5, AY = 690;
  const W = R + 15, H = genai ? 800 : 750;
  const years = genai ? [1950, 1960, 1970, 1980, 1990, 2000, 2010, 2020, 2021, 2022, 2023, 2024, 2025, 2026] : [1950, 1960, 1970, 1980, 1990, 2000, 2010, 2020];

  const axis = g({ step: 1, anim: "draw", style: "--dur:1.2s" }, arrow(10, AY, R + 3, AY, { head: 14 }));
  const ticks = years.map((y, i) => g({ step: 1, anim: "fade", style: `--delay:${0.25 + i * 0.12}s` },
    line(X(y), AY - 16, X(y), AY + 16), text(X(y), AY + 46, String(y), { size: 21, anchor: "middle", fill: genai && y > 2020 ? C.red : C.ink })));
  // genai: scale change marked on the axis and explained below it
  const scale = !genai ? [] : [g({ step: 1, anim: "fade", style: "--delay:1.6s",
    tip: "**Change of scale**: until 2020 each tick is a **decade**, from 2020 each tick is a **single year** – generative AI has developed at a tremendous pace." },
    `<path d="M${X(2020) + 22},${AY + 12} l10,-24 M${X(2020) + 32},${AY + 12} l10,-24" stroke="${C.red}" stroke-width="3" stroke-linecap="round"/>`,
    `<path d="M${X(1950)},${AY + 62} v10 H${X(2020) - 4} v-10" stroke="${C.grey}" stroke-width="1.6" fill="none"/>`,
    text((X(1950) + X(2020)) / 2, AY + 98, "10-year steps", { size: 21, anchor: "middle", fill: C.grey }),
    `<path d="M${X(2020) + 4},${AY + 62} v10 H${X(2026)} v-10" stroke="${C.red}" stroke-width="2" fill="none"/>`,
    text((X(2020) + X(2026)) / 2, AY + 98, "1-year steps", { size: 21, anchor: "middle", fill: C.red }),
    hit(X(1950), AY + 55, X(2026) - X(1950), 55))];

  const aiTip = "**Artificial Intelligence** – technologies that simulate human intelligence: reasoning, problem-solving, learning and decision-making.\nEarly AI (1950s+) was mostly rule-based.";
  const mlTip = "**Machine Learning** – a subset of AI: algorithms learn patterns from data instead of following hand-coded rules, and use them for predictions or decisions.";
  const dlTip = "**Deep Learning** – a subset of ML that uses neural networks with many layers to model complex patterns in large datasets (images, speech, text).";

  const ai = [
    g({ step: 2, anim: "grow", tip: aiTip, style: `--origin:15px 680px` }, box(15, 15, R - 15, 665, 30, C.ai)),
    g({ step: 2, anim: "fade", style: "--delay:.5s" }, text(190, 108, "ARTIFICIAL\nINTELLIGENCE", { font: "title", size: 36, anchor: "middle", lh: 1.3 })),
    g({ step: 2, anim: "fade", style: "--delay:.7s" }, text(65, 200, "Early artificial intelligence\nstirs excitement.", { size: 18 })),
    // chess: the defeated king topples over, the winner stands
    g({ step: 2, anim: "fade", style: "--delay:.9s", tip: "**Symbolic AI:** search + hand-crafted rules. Its showcase: chess programs – culminating in IBM's Deep Blue beating world champion Garry Kasparov (1997)." },
      hit(60, 250, 230, 210),
      g({ step: 2, anim: "topple", style: "--origin:246px 446px;--angle:-90deg;--delay:1.7s" },
        g({ transform: "rotate(90 246 446)" }, king(221, 446, 0.62, C.dl, C.ai))),
      g({ step: 2, anim: "move", style: "--from:translate(-70px,0);--dur:.8s;--delay:1s" }, king(140, 446, 1, C.dl, C.ai))),
  ];

  const ml = [
    g({ step: 3, anim: "grow", tip: mlTip, style: "--origin:400px 680px" }, box(400, 135, R - 400, 545, 30, C.ml)),
    g({ step: 3, anim: "fade", style: "--delay:.5s" }, text(537, 232, "MACHINE\nLEARNING", { font: "title", size: 36, anchor: "middle", lh: 1.3 })),
    g({ step: 3, anim: "fade", style: "--delay:.7s" }, text(450, 316, "Machine learning begins\nto flourish.", { size: 18 })),
    g({ step: 3, anim: "fade", style: "--delay:.9s", tip: "**Spam filter** – a classic ML application: the model learns from labelled e-mails which patterns indicate spam and moves those e-mails to the bin." },
      hit(425, 360, 225, 225),
      g({ step: 3, anim: "pop", style: "--delay:1s" }, envelope(432, 372, 60, 42, "#fff")),
      g({ step: 3, anim: "pop", style: "--delay:1.15s" }, envelope(578, 372, 60, 42, "#fff")),
      g({ step: 3, anim: "pop", style: "--delay:1.3s" },
        rpath("M497,402 H573 V461 H497 Z", { strokeWidth: 3, fill: C.ml, fillStyle: "solid", roughness: 0.6 }),
        envelope(505, 410, 60, 42, "#fff")),
      g({ step: 3, anim: "draw", style: "--delay:1.5s;--dur:.5s" }, arrow(535, 463, 535, 492, { head: 9, width: 2.6 })),
      g({ step: 3, anim: "pop", style: "--delay:1.7s" },
        rpath("M510,503 L516,570 H554 L560,503 Z", { strokeWidth: 3, roughness: 0.6 }),
        line(502, 500, 568, 500, { strokeWidth: 3.2 }), rpath("M524,500 V492 H546 V500", { strokeWidth: 3 }),
        line(527, 512, 529, 560, { strokeWidth: 2.6 }), line(535, 512, 535, 560, { strokeWidth: 2.6 }), line(543, 512, 541, 560, { strokeWidth: 2.6 }))),
    // a spam e-mail drops into the bin (one-shot, invisible in the final picture)
    g({ step: 3, anim: "fall", style: "--delay:2.2s;--to:translate(0px,95px) rotate(18deg) scale(.45);transform-box:fill-box;transform-origin:center" },
      envelope(510, 413, 50, 35, C.red, "#fff")),
  ];

  const dog = [
    rpath("M775,478 H885 V588 H775 Z", { stroke: "#fff", strokeWidth: 3, roughness: 0.7 }),
    ellipse(830, 538, 64, 58, { stroke: "#fff", fill: "#fff", fillStyle: "solid", roughness: 0.5 }),
    ellipse(800, 528, 22, 46, { stroke: "#fff", fill: "#c3fae8", fillStyle: "solid", roughness: 0.5, strokeWidth: 2 }),
    ellipse(860, 528, 22, 46, { stroke: "#fff", fill: "#c3fae8", fillStyle: "solid", roughness: 0.5, strokeWidth: 2 }),
    `<circle cx="819" cy="530" r="4" fill="${C.dl}"/><circle cx="841" cy="530" r="4" fill="${C.dl}"/>`,
    `<ellipse cx="830" cy="547" rx="7" ry="5" fill="${C.ink}"/>`,
    `<path d="M822,556 Q830,562 838,556" stroke="${C.ink}" stroke-width="2" fill="none" stroke-linecap="round"/>`,
  ];
  const layer = (y, d) => g({ step: 4, anim: "pop", style: `--delay:${d}s` },
    rpath(`M918,${y} L1004,${y} L986,${y + 14} L900,${y + 14} Z`, { stroke: "#fff", strokeWidth: 2.6, roughness: 0.6 }));
  const dl = [
    g({ step: 4, anim: "grow", tip: dlTip, style: "--origin:745px 680px" }, box(745, 262, R - 745, 418, 30, C.dl)),
    g({ step: 4, anim: "fade", style: "--delay:.5s" }, text(856, 342, "DEEP\nLEARNING", { font: "title", size: 36, anchor: "middle", fill: "#fff", lh: 1.3 })),
    g({ step: 4, anim: "fade", style: "--delay:.7s" }, text(770, 425, "Deep learning breakthroughs\ndrive AI boom.", { size: 18, fill: "#fff" })),
    g({ transform: genai ? "translate(765,495) scale(0.72) translate(-765,-470)" : undefined },
    g({ step: 4, anim: "fade", style: "--delay:.9s", tip: "**Image recognition** – deep neural networks learn features directly from millions of labelled images. Breakthrough: AlexNet wins the ImageNet challenge (2012)." },
      hit(765, 460, 460, 140),
      g({ step: 4, anim: "pop", style: "--delay:1s" }, ...dog),
      g({ step: 4, anim: "fade", style: "--delay:1.2s" }, text(918, 492, "01011\n11010", { size: 17, fill: "#fff", lh: 1.15 })),
      layer(520, 1.3), layer(540, 1.4), layer(560, 1.5), layer(580, 1.6),
      g({ step: 4, anim: "draw", style: "--delay:1.4s;--dur:.5s" }, arrow(890, 535, 912, 535, { head: 8, color: "#fff", width: 2.4 })),
      g({ step: 4, anim: "move", style: "--from:translate(-150px,60px);--delay:1.7s;--dur:1.3s" },
        circle(1018, 518, 34, { stroke: "#fff", strokeWidth: 3 }), line(1030, 530, 1046, 547, { stroke: "#fff", strokeWidth: 4 })),
      g({ step: 4, anim: "pop", style: "--delay:2.9s" }, text(1070, 575, "“dog” ✓", { size: 22, fill: "#fff" })))),
  ];

  // ---------- Generative AI (module 3) ----------
  const genaiTip = "**Generative AI** – deep learning models, above all **large language models (LLMs)**, that generate new content: text, code, images.\nBreakthrough for the broad public: ChatGPT (November 2022).";
  const bubble = (x, y, w, h, tail) => rpath(`M${x + 8},${y} H${x + w - 8} Q${x + w},${y} ${x + w},${y + 8} V${y + h - 8} Q${x + w},${y + h} ${x + w - 8},${y + h} ` +
    (tail === "l" ? `H${x + 30} L${x + 14},${y + h + 14} L${x + 18},${y + h} H${x + 8}` : `H${x + w - 18} L${x + w - 14},${y + h + 14} L${x + w - 30},${y + h} H${x + 8}`) +
    ` Q${x},${y + h} ${x},${y + h - 8} V${y + 8} Q${x},${y} ${x + 8},${y} Z`, { stroke: "#fff", strokeWidth: 2.2, roughness: 0.5 });
  const GX = X(2022), GY = 290;   // the GenAI frame starts with ChatGPT (end of 2022)
  const MS = [[2022.5, "ChatGPT", "**ChatGPT** (Nov 2022): an LLM chatbot reaches 100 million users within two months."],
    [2023.5, "GPT-4", "**GPT-4** (Mar 2023) and other frontier LLMs: much stronger reasoning, images as input."],
    [2024.5, "reasoning\nmodels", "**Reasoning models** (2024): LLMs that 'think' step by step before answering."],
    [2025.5, "AI agents", "**AI agents** (2025): LLMs that plan and use tools autonomously to solve multi-step tasks."]];
  const gen = !genai ? [] : [
    g({ step: 5, anim: "grow", tip: genaiTip, style: `--origin:${GX}px 680px` }, box(GX, GY, R - 10 - GX, 670 - GY, 26, "#062b24")),
    g({ step: 5, anim: "fade", style: "--delay:.5s" }, text(GX + 28, GY + 56, "GENERATIVE AI", { font: "title", size: 36, fill: "#fff" })),
    g({ step: 5, anim: "fade", style: "--delay:.7s" }, text(GX + 28, GY + 92, "Generative models make AI\naccessible to a broad audience.", { size: 18, fill: "#fff" })),
    g({ step: 5, anim: "fade", style: "--delay:.9s", tip: "**Chatbots** answer questions in natural language, e.g. summarising the risks in an annual report." },
      hit(GX + 20, GY + 140, 480, 140),
      g({ step: 5, anim: "pop", style: "--delay:1s" }, bubble(GX + 28, GY + 148, 236, 42, "l"), text(GX + 40, GY + 176, "Key risks in this report?", { size: 18, fill: "#fff" })),
      g({ step: 5, anim: "pop", style: "--delay:1.6s" }, bubble(GX + 236, GY + 206, 252, 62, "r"), text(GX + 248, GY + 232, "1. Supply chain disruption\n2. Interest rates …", { size: 17, fill: "#c3fae8", lh: 1.2 }))),
    // milestones, one per year: the pace of generative AI
    ...MS.map(([yr, label, tip], i) => g({ step: 5, anim: "pop", style: `--delay:${2.2 + i * 0.35}s`, tip },
      `<path d="M${X(yr)},${GY + 352} V${AY - 18}" stroke="#c3fae8" stroke-width="1.6" stroke-dasharray="3 5"/>`,
      `<circle cx="${X(yr)}" cy="${GY + 352}" r="6" fill="#c3fae8"/>`,
      text(X(yr), GY + (label.includes("\n") ? 312 : 334), label, { size: 17, anchor: "middle", fill: "#c3fae8", lh: 1.1 }),
      hit(X(yr) - 50, GY + 300, 100, 60))),
  ];

  // ---------- NLP band on top (module 2+) ----------
  const OFF = nlp ? 230 : 0, step = genai ? 6 : 5, NLPC = "#04594b";
  const nlpTip = "**Natural Language Processing (NLP)** – making computers understand and generate human language.\nIt uses methods from all three fields: rules (AI), tf-idf + classic ML, embeddings and transformers (DL).";
  const face = (cx, cy, mouth, fill) => (fill ? `<circle cx="${cx}" cy="${cy}" r="13" fill="${fill}"/>` : "") + circle(cx, cy, 26, { stroke: "#fff", strokeWidth: 2, roughness: 0.4 }) +
    `<circle cx="${cx - 4.5}" cy="${cy - 3}" r="1.8" fill="#fff"/><circle cx="${cx + 4.5}" cy="${cy - 3}" r="1.8" fill="#fff"/>` +
    `<path d="M${cx - 6},${cy + 5 - mouth} Q${cx},${cy + 5 + 2 * mouth} ${cx + 6},${cy + 5 - mouth}" stroke="#fff" stroke-width="2" fill="none" stroke-linecap="round"/>`;
  const band = !nlp ? [] : [
    g({ step, anim: "grow", tip: nlpTip, style: "--origin:65px 290px" }, box(65, 25, R - 75, OFF + 60, 30, NLPC)),
    g({ step, anim: "fade", style: "--delay:.5s" }, text(300, 82, "NATURAL LANGUAGE\nPROCESSING", { font: "title", size: 36, anchor: "middle", fill: "#fff", lh: 1.3 })),
    g({ step, anim: "fade", style: "--delay:.7s" }, text(110, 175, "Important field where AI, ML, and DL\nare being applied.", { size: 18, fill: "#fff" })),
    g({ step, anim: "fade", style: "--delay:.9s", tip: "**Sentiment analysis** – an early NLP classic: is a news article or a review positive, neutral or negative? A claim like *“Broken rear window while parked.”* reads **negative**." },
      hit(510, 45, 130, 185),
      face(522, 92, -2, "#fa5252"), face(565, 68, 0), face(608, 92, 3),   // the needle selects "negative"
      `<path d="M528,128 A40,40 0 0 1 602,128" stroke="#fff" stroke-width="3" fill="none" stroke-linecap="round"/>`,
      g({ step, anim: "pendulum", style: "--origin:565px 140px;--delay:1.2s" }, line(565, 140, 541, 113, { stroke: "#fff", strokeWidth: 3.2 }), `<circle cx="565" cy="140" r="5" fill="#fff"/>`),
      rpath("M520,170 L600,158 L622,205 L542,218 Z", { stroke: "#fff", strokeWidth: 2.6, roughness: 0.6 }),
      line(534, 177, 590, 169, { stroke: "#fff", strokeWidth: 1.8 }), line(540, 189, 597, 181, { stroke: "#fff", strokeWidth: 1.8 }), line(546, 201, 603, 193, { stroke: "#fff", strokeWidth: 1.8 })),
    g({ step, anim: "fade", style: "--delay:1.4s", tip: "**Text as numbers** – NLP turns text (e.g. insurance claim descriptions) into vectors that ML models can process." },
      hit(690, 60, R - 760, 160),
      text(700, 105, "“Broken rear window while parked.”", { size: 24, fill: "#fff" }),
      g({ step, anim: "draw", style: "--delay:1.8s;--dur:.6s" }, arrow(760, 128, 760, 172, { color: "#c3fae8", width: 2.4, head: 11 })),
      g({ step, anim: "fade", style: "--delay:2.3s" }, text(700, 210, "[ 0.31, −0.27, 1.12, …, −0.09 ]", { size: 24, fill: "#c3fae8" }))),
  ];

  const core = [axis, ticks, scale, ai, ml, dl, gen].flat().join("\n");
  figure({
    name, w: W, h: H + OFF, outDir,
    title: genai ? "AI, ML, DL, NLP & Generative AI" : nlp ? "AI, ML, DL & NLP" : "AI, ML & DL",
    desc: "Artificial intelligence contains machine learning, which contains deep learning" + (genai ? ", which contains generative AI" : "") +
      ", shown on a timeline from 1950." + (nlp ? " Natural language processing applies methods from all of them." : ""),
    // with the NLP band, the timeline moves down: a nested <svg> keeps all animation origins in its own coordinates
    body: [...band, nlp ? `<svg x="0" y="${OFF}" width="${W}" height="${H}" overflow="visible">${core}</svg>` : core].join("\n"),
  });
}


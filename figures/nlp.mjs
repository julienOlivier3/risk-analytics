// Interactive figures for module 2 (NLP).  Run:  node figures/nlp.mjs
import path from "node:path";
import { fileURLToPath } from "node:url";
import { C, arrow, box, circle, curve, figure, g, hit, line, linearPath, resetSeed, rpath, text } from "./lib.mjs";
import { car } from "./icons.mjs";
import { aiMlDl } from "./timeline.mjs";

const OUT = path.join(path.dirname(fileURLToPath(import.meta.url)), "..", "2_nlp", "img");
const PINK = "#ffe3e3", GREYF = "#f1f3f5";
export const CLAIM = "Broken rear window while parked. Window splinter caused damage to other vehicle.";

// ---------- helpers ----------
/** Approximate width of Virgil text (glyphs are forced to it via textLength, so boxes always fit). */
export const tw = (s, size) => s.length * size * 0.5;
/** A sentence as individually placed words. Returns { svg, pos: [[x0, x1], …] }. */
export function sentence(x, y, words, { size = 28, gap = 0.42, fill = C.ink, styles = {} } = {}) {
  let cx = x;
  const pos = [], parts = [];
  words.forEach((w, i) => {
    const wd = tw(w, size);
    parts.push(text(cx, y, w, { size, fill: styles[i] || fill, extra: `textLength="${wd.toFixed(1)}" lengthAdjust="spacingAndGlyphs"` }));
    pos.push([cx, cx + wd]);
    cx += wd + size * gap;
  });
  return { svg: parts.join(""), pos, end: cx };
}
/** Rounded "token" box with a centered label. */
export const token = (x, y, w, h, label, { fill = GREYF, ink = C.ink, stroke = C.ink, size = 24, font = "hand", sw = 1.8 } = {}) =>
  box(x, y, w, h, 10, fill, { stroke, strokeWidth: sw }) + text(x + w / 2, y + h / 2 + size * 0.35, label, { size, fill: ink, anchor: "middle", font });
/** Vertical vector: rounded column with entries; rows = [[y, label, color?], …]. */
const column = (x, y, w, h, fill, rows, { size = 30, stroke = C.ink } = {}) =>
  box(x, y, w, h, 18, fill, { stroke, strokeWidth: 2 }) +
  rows.map(([ry, s, col]) => text(x + w / 2, ry, s, { size, anchor: "middle", fill: col || C.ink })).join("");
const vdots = (x, y) => text(x, y, "⋮", { size: 18, anchor: "middle", fill: C.grey });

// =====================================================================================
// claims_processing: traditional vs. automated claim processing
// =====================================================================================
function claimsProcessing() {
  resetSeed(401);
  const XS = [440, 655, 870, 1085, 1300], YT = 210, YB = 545, R = 85;
  const TRAD = [["Claim\nSubmission\nby Phone", "#f8f9fa", C.ink, "Policyholder reports the claim by **phone**; an agent types it into the system."],
    ["Manual\nDocument\nProcessing", "#e9ecef", C.ink, "Clerks read, check and file documents (police report, invoices, photos) **by hand**."],
    ["Manual/Rule-\nbased Claim\nAdjudication", "#ced4da", C.ink, "Coverage decision by staff following **fixed rules** – slow and inconsistent."],
    ["Third-party/\nOn-site Damage\nEvaluation", "#868e96", "#fff", "An adjuster or a third party **inspects the damage on site**."],
    ["Rule-based\nFraud\nDetection", "#495057", "#fff", "Hand-written rules flag suspicious claims – easy to game, many **false alarms**."]];
  const AUTO = [["Self-service\nClaim\nSubmission", C.ai, C.ink, "**Self-service** via app or web portal – 24/7, structured data from the start."],
    ["Intelligent\nDocument\nProcessing", C.ml, C.ink, "**Document AI** extracts the relevant fields from scanned documents."],
    ["NLP-based\nClaim\nAdjudication", "#087f5b", "#fff", "**NLP** reads the free-text claim description to categorise, route and decide the claim – **the use case of this module**."],
    ["Computer\nVision Damage\nEvaluation", C.dl, "#fff", "**Computer vision** estimates the repair cost from photos of the damage."],
    ["ML-Based\nFraud\nDetection", "#1b3b36", "#fff", "**ML models** score the fraud risk of every claim and prioritise investigations."]];
  const circ = (cx, cy, [label, fill, ink, tip], step, d) => g({ step, anim: "pop", tip, style: `--delay:${d}s` },
    circle(cx, cy, 2 * R, { fill, fillStyle: "solid", strokeWidth: 2.8, roughness: 0.8 }),
    text(cx, cy - 18, label, { font: "title", size: 19, anchor: "middle", fill: ink, lh: 1.15 }));
  // curly brace over a whole row (x1..x2), tip pointing up to the row's label
  const brace = (x1, x2, y) => { const m = (x1 + x2) / 2;
    return rpath(`M${x1},${y + 14} Q${x1},${y} ${x1 + 16},${y} H${m - 16} Q${m},${y} ${m},${y - 14} Q${m},${y} ${m + 16},${y} H${x2 - 16} Q${x2},${y} ${x2},${y + 14}`,
      { strokeWidth: 2.4, roughness: 0.5 }); };
  const crashCar = (x, flip, color) => `<g transform="translate(${x},372) scale(${flip ? -1 : 1},1)">${car(0, 0, "sedan", color, 3)}</g>`;
  const body = [
    // the accident
    g({ tip: "A car accident – the start of every motor insurance claim." }, hit(20, 330, 330, 120),
      g({ step: 1, anim: "move", style: "--from:translate(-70px,0);--dur:.9s" }, crashCar(30, false, "#343a40")),
      g({ step: 1, anim: "move", style: "--from:translate(70px,0);--dur:.9s" }, crashCar(330, true, "#495057")),
      g({ step: 1, anim: "pop", style: "--delay:.9s" }, ...[...Array(10)].map((_, i) => {
        const a = (i / 10) * 2 * Math.PI, r1 = 22, r2 = 48 + (i % 2) * 14;
        return line(180 + r1 * Math.cos(a), 410 + r1 * Math.sin(a), 180 + r2 * Math.cos(a), 410 + r2 * Math.sin(a), { strokeWidth: 1.6, roughness: 0.5 });
      }))),
    // traditional
    g({ step: 2, anim: "fade" }, text(870, 52, "Traditional Claim Processing", { size: 34, anchor: "middle" })),
    g({ step: 2, anim: "draw", style: "--dur:.8s" }, brace(XS[0] - R, XS[4] + R, 86)),
    ...TRAD.map((c, i) => circ(XS[i], YT, c, 2, 0.2 + i * 0.25)),
    ...XS.slice(0, 4).map((x, i) => g({ step: 2, anim: "fade", style: `--delay:${0.35 + i * 0.25}s` }, arrow(x + R + 14, YT, x + 215 - R - 14, YT, { color: "#ff8787", width: 2, head: 10 }))),
    // automated
    g({ step: 3, anim: "fade" }, text(870, 395, "Automated Claim Processing", { size: 34, anchor: "middle" })),
    g({ step: 3, anim: "draw", style: "--dur:.8s" }, brace(XS[0] - R, XS[4] + R, 429)),
    g({ step: 3, anim: "growx", style: "--origin:350px 545px;--dur:1.4s" },
      `<path d="M350,520 H1330 V488 L1405,545 L1330,602 V570 H350 Z" fill="#ffc9c9"/>`),
    ...AUTO.map((c, i) => circ(XS[i], YB, c, 3, 0.2 + i * 0.25)),
    // focus of the module
    g({ step: 4, anim: "draw", style: "--dur:.8s" }, circle(XS[2], YB, 2 * R + 26, { stroke: C.red, strokeWidth: 3, roughness: 1.2 })),
    g({ step: 4, anim: "fade", style: "--delay:.6s" }, text(XS[2], YB + R + 50, "← this module", { size: 22, fill: C.red, anchor: "middle" })),
  ];
  figure({ name: "claims_processing", w: 1420, h: 690, outDir: OUT, title: "Traditional vs. automated claim processing",
    desc: "Five steps of claim processing, done manually (traditional) or with AI (automated); NLP-based claim adjudication is the focus.", body: body.join("\n") });
}

// =====================================================================================
// linguistic_domains: lexical → syntax → semantics → pragmatics
// =====================================================================================
function linguisticDomains() {
  resetSeed(411);
  const L = [ // [x, y, w, title, description, fill, ink, method, tip]
    [12, 680, 885, "Lexical", "The vocabulary of a language", C.ai, C.ink, "BoW · tf-idf",
      "**Lexical** – the words themselves: *broken, rear, window, parked …*\nCaptured by count-based vectors (bag-of-words, tf-idf)."],
    [60, 465, 790, "Syntax", "The rules governing sentence\nstructure and word order", C.ml, C.ink, "BERT",
      "**Syntax** – how words combine: in *'Window splinter caused damage'* the splinter caused the damage, not the other way round.\nWord order matters – bag-of-words ignores it, transformers (BERT) model it."],
    [105, 250, 700, "Semantics", "The meaning of words and sentences,\nincluding relationships between words", C.dl, "#fff", "word2vec · GloVe · BERT",
      "**Semantics** – meaning: *window ≈ glass*, *vehicle ≈ car*; *bank* (money) ≠ *bank* (river).\nWord embeddings capture word meaning, contextual embeddings (BERT, SBERT) meaning in context."],
    [170, 40, 570, "Pragmatics", "Intended meaning of language, including\ntone, intent, and conversational nuances", "#062b24", "#fff", "LLMs",
      "**Pragmatics** – intended meaning: *'Great, another broken window…'* is not praise.\nNeeds context and world knowledge – large language models get closest."],
  ];
  const body = [];
  L.forEach(([x, y, w, title, desc, fill, ink, method, tip], i) => {
    body.push(g({ step: i + 1, anim: "move", tip, style: "--from:translate(0,-60px);--dur:.8s" },
      box(x, y, w, 165, 22, fill, { strokeWidth: 2.2 }),
      text(x + w / 2, y + 58, title, { size: 36, anchor: "middle", fill: ink }),
      text(x + w / 2, y + 108, desc, { size: 19, anchor: "middle", fill: ink, lh: 1.3 })));
    const pw = method.length * 9 + 28;
    body.push(g({ step: 5, anim: "pop", style: `--delay:${0.2 + i * 0.2}s`, tip: `Text vectorization methods that capture the **${title.toLowerCase()}** level: ${method}.` },
      box(x + w - pw - 14, y + 12, pw, 32, 16, "#fff", { strokeWidth: 1.4, stroke: C.dl }),
      text(x + w - 14 - pw / 2, y + 34, method, { font: "title", size: 15, anchor: "middle", fill: C.dl })));
  });
  body.push(g({ step: 4, anim: "fade", style: "--delay:.5s", tip: "Higher levels build on the lower ones and are harder to capture – newer vectorization methods climb up the pyramid." },
    rpath("M972,840 L988,95 L1004,840 Z", { strokeWidth: 2, roughness: 0.6 }), rpath("M962,112 L988,72 L1014,112", { strokeWidth: 2.4, roughness: 0.6 }),
    text(988, 50, "+", { size: 28, anchor: "middle" }), text(988, 878, "−", { size: 28, anchor: "middle" }),
    text(1040, 455, "Language complexity", { size: 26, anchor: "middle", extra: 'transform="rotate(-90 1040 455)"' }), hit(955, 40, 110, 850)));
  figure({ name: "linguistic_domains", w: 1080, h: 890, outDir: OUT, title: "Levels of language complexity",
    desc: "Lexical, syntax, semantics and pragmatics – increasing language complexity, and the vectorization methods that capture them.", body: body.join("\n") });
}

// =====================================================================================
// tf and tf-idf vectors of the example claim
// =====================================================================================
const N = 163908;
const VOC = [ // [word, tf, document frequency]
  ["aa", 0, 27], ["aal", 0, 1], ["broken", 1, 3542], ["damage", 1, 31754], ["rear", 1, 18128],
  ["splinter", 1, 30], ["vehicle", 1, 27696], ["window", 2, 1541], ["zucchini", 0, 3]];
const ROWY = [122, 170, 268, 352, 436, 522, 607, 692, 777];
const DOTY = [221, 312, 396, 482, 566, 650, 736];
const idf = df => Math.log(N / df) + 1;
const fmt = n => n.toLocaleString("en-US");

function tfFigures() {
  for (const withIdf of [false, true]) {
    resetSeed(421);
    const COLX = withIdf ? 925 : 940, IDX = 1232, RX = withIdf ? 1538 : COLX, LX = withIdf ? 1690 : 1090;
    const claim = text(10, 400, "Broken rear window while parked.\nWindow splinter caused damage to\nother vehicle.", { size: 27, lh: 1.3 });
    const s = withIdf ? 3 : 2;   // step of the result column
    const body = [
      g({ step: 1, anim: "fade", tip: `**Claim description** (one document of the corpus):\n*${CLAIM}*` }, claim, hit(5, 365, 480, 130)),
      g({ step: 1, anim: "draw", style: "--delay:.4s;--dur:.5s" }, arrow(548, 425, 670, 425, { head: 14, width: 2.4 })),
      g({ step: 1, anim: "fade", style: "--delay:.7s" }, text(740, 432, "x_{(V × 1)}", { font: "math", size: 34 }), text(870, 432, "=", { size: 34 })),
      // which words count (tf figure only)
      ...(withIdf ? [] : [g({ step: 2, anim: "fade", tip: "Only words of the vocabulary count. **Stopwords** (while, to, other) are removed; *parked* and *caused* are not in the vocabulary (it only holds dictionary base forms)." },
        text(10, 560, "counted:", { size: 20, fill: C.dl }),
        text(10, 592, "broken · rear · window · window\nsplinter · damage · vehicle", { size: 20, fill: C.dl, lh: 1.35 }),
        text(10, 680, "ignored:", { size: 20, fill: C.grey }),
        text(10, 712, "while · to · other (stopwords)\nparked · caused (not in vocabulary)", { size: 20, fill: C.grey, lh: 1.35 }), hit(5, 535, 480, 220))]),
    ];
    // tf column
    const tfStep = withIdf ? 1 : 3;
    body.push(g({ step: tfStep, anim: "fade", style: withIdf ? "--delay:.9s" : "--delay:.3s" },
      text(COLX + 55, 40, "tf", { size: 36, anchor: "middle" }),
      column(COLX, 75, 110, 760, withIdf ? GREYF : "#c3fae8", [], { stroke: withIdf ? C.ink : C.ml }), ...DOTY.map(y => vdots(COLX + 55, y))));
    VOC.forEach(([w, tf], i) => body.push(g({ step: tfStep, anim: "pop", style: `--delay:${(withIdf ? 1 : 0.5) + i * 0.08}s` },
      text(COLX + 55, ROWY[i] + 12, String(tf), { size: 34, anchor: "middle", fill: tf === 2 && !withIdf ? C.red : C.ink }))));
    if (!withIdf) {
      VOC.forEach(([w, tf], i) => body.push(g({ step: 3, anim: "fade", style: `--delay:${0.5 + i * 0.08}s`,
        tip: tf ? `**${w}** appears **${tf}×** in the claim → ${tf}` : `**${w}** does not appear in the claim → 0.${w === "zucchini" ? "\nMost of the V = 16,283 entries are 0: a **sparse vector**." : ""}` },
        text(LX, ROWY[i] + 12, w, { size: 32 }), hit(COLX - 10, ROWY[i] - 30, 330, 50))));
      body.push(g({ step: 3, anim: "fade", style: "--delay:1.5s", tip: "**Bag-of-words**: the claim becomes a vector with one entry per vocabulary word (V = 16,283). Word order is lost." },
        text(COLX + 55, 900, "one entry per vocabulary word (V = 16,283)", { size: 20, fill: C.dl, anchor: "middle" }), hit(COLX - 200, 875, 520, 40)));
      figure({ name: "tf", w: 1250, h: 930, outDir: OUT, title: "Bag-of-words (term frequency) vector",
        desc: "The claim 'Broken rear window while parked. Window splinter caused damage to other vehicle.' as a term frequency vector over the vocabulary.", body: body.join("\n") });
      continue;
    }
    // idf column
    body.push(g({ step: 2, anim: "fade" },
      text(IDX + 55, 40, "idf", { size: 36, anchor: "middle" }),
      column(IDX, 75, 110, 760, GREYF, []), ...DOTY.map(y => vdots(IDX + 55, y)),
      text(1100, 440, "·", { size: 40, anchor: "middle" }), text(1135, 448, "(log(", { size: 40 }), text(1350, 448, ") + 1)  =", { size: 40 })));
    VOC.forEach(([w, , df], i) => body.push(g({ step: 2, anim: "pop", style: `--delay:${0.3 + i * 0.08}s`,
      tip: `**${w}** occurs in **${fmt(df)}** of N = ${fmt(N)} claims.\nidf = log(N / ${fmt(df)}) + 1 = **${idf(df).toFixed(2)}** – the rarer the word, the higher the weight.` },
      text(IDX + 55, ROWY[i] + 8, `N/${fmt(df)}`, { size: 19, anchor: "middle", fill: w === "window" ? C.red : C.ink }), hit(IDX, ROWY[i] - 25, 110, 45))));
    body.push(g({ step: 2, anim: "fade", style: "--delay:1.2s", tip: `Corpus: **N = ${fmt(N)}** claim descriptions.` },
      text(1180, 900, `N = ${fmt(N)}: number of claims in the corpus`, { size: 20, fill: C.red, anchor: "middle" }),
      curve([[1140, 875], [1145, 790], [1240, 700]], { stroke: C.red, strokeWidth: 1.6 }), hit(900, 875, 560, 40)));
    body.push(g({ step: 2, anim: "fade", style: "--delay:1.5s", tip: "Document frequency of 'window': it appears in 1,541 claims." },
      text(1520, 960, "1,541 claims in the corpus contain the word ‘window’", { size: 20, fill: C.red, anchor: "middle" }),
      curve([[1440, 935], [1430, 800], [1340, 712]], { stroke: C.red, strokeWidth: 1.6 }), hit(1230, 935, 580, 40)));
    // result
    body.push(g({ step: 3, anim: "fade" },
      text(RX + 55, 40, "tf-idf", { size: 36, anchor: "middle" }),
      column(RX, 75, 110, 760, "#c3fae8", [], { stroke: C.ml }), ...DOTY.map(y => vdots(RX + 55, y))));
    VOC.forEach(([w, tf, df], i) => {
      const v = tf * idf(df);
      body.push(g({ step: 3, anim: "pop", style: `--delay:${0.3 + i * 0.1}s`,
        tip: tf ? `**${w}**: ${tf} × (log(${fmt(N)} / ${fmt(df)}) + 1) = **${v.toFixed(2)}**` : `**${w}** is not in the claim: 0 × idf = 0` },
        text(RX + 55, ROWY[i] + 12, tf ? v.toFixed(1) : "0", { size: 32, anchor: "middle", fill: w === "window" ? C.red : C.ink }),
        text(LX, ROWY[i] + 12, w, { size: 32 }), hit(RX - 10, ROWY[i] - 30, 330, 50)));
    });
    body.push(g({ step: 4, anim: "fade", tip: "Rare words (*splinter*, *window*) now dominate; frequent words (*damage*, *vehicle*) are down-weighted." },
      text(RX + 140, 900, "rare words get high weights", { size: 22, fill: C.dl, anchor: "middle" }), hit(RX - 20, 875, 330, 40)));
    figure({ name: "tf-idf", w: 1850, h: 990, outDir: OUT, title: "Tf-idf vector",
      desc: "tf-idf = tf · (log(N / df) + 1) for the example claim; rare words like 'window' (11.3) and 'splinter' (9.6) get high weights.", body: body.join("\n") });
  }
}

// =====================================================================================
// "bank": word_embedding (context defines meaning) and polysemy (static embeddings fail)
// =====================================================================================
function bankBuilding(x, y) {   // centre-top (x, y), ≈ 220 × 150
  const o = { strokeWidth: 1.8, roughness: 0.6 };
  return [rpath(`M${x - 110},${y + 42} L${x},${y} L${x + 110},${y + 42} Z`, o), text(x, y + 34, "BANK", { font: "title", size: 15, anchor: "middle" }),
    rpath(`M${x - 115},${y + 42} H${x + 115} V${y + 52} H${x - 115} Z`, o),
    ...[-90, -54, -18, 18, 54, 90].map(dx => rpath(`M${x + dx - 7},${y + 54} H${x + dx + 7} V${y + 128} H${x + dx - 7} Z`, { ...o, strokeWidth: 1.4 })),
    rpath(`M${x - 120},${y + 130} H${x + 120} V${y + 140} H${x - 120} Z M${x - 128},${y + 140} H${x + 128} V${y + 150} H${x - 128} Z`, o)].join("");
}
function river(x, y) {          // ≈ 280 × 150: grassy bank, reeds, water
  const reeds = [[95, 62], [112, 78], [128, 55], [150, 70], [168, 48], [186, 66], [205, 58]].map(([dx, h], i) =>
    line(x + dx, y + 78, x + dx + (i % 2 ? 4 : -3), y + 78 - h, { stroke: "#2b8a3e", strokeWidth: 1.8, roughness: 0.6 }) +
    (i % 2 ? `<ellipse cx="${x + dx + 3}" cy="${y + 90 - h}" rx="3.5" ry="9" fill="#8d6e63"/>` : ""));
  return [
    `<path d="M${x},${y + 150} Q${x + 140},${y + 128} ${x + 280},${y + 150} V${y + 112} Q${x + 140},${y + 96} ${x},${y + 108} Z" fill="#d0ebff"/>`,
    rpath(`M${x + 10},${y + 105} Q${x + 70},${y + 70} ${x + 150},${y + 78} Q${x + 220},${y + 82} ${x + 270},${y + 100} Q${x + 150},${y + 92} ${x + 10},${y + 105} Z`,
      { fill: "#b2f2bb", fillStyle: "solid", stroke: "#2b8a3e", strokeWidth: 1.6, roughness: 0.8 }),
    ...reeds,
    ...[0, 1].map(k => curve([[x + 30 + k * 40, y + 125 + k * 12], [x + 120, y + 120 + k * 12], [x + 230, y + 128 + k * 10]], { stroke: "#4dabf7", strokeWidth: 1.6, roughness: 1 })),
    `<ellipse cx="${x + 235}" cy="${y + 100}" rx="14" ry="7" fill="#868e96"/><ellipse cx="${x + 52}" cy="${y + 104}" rx="10" ry="5" fill="#adb5bd"/>`].join("");
}
const S1 = ["I", "need", "to", "go", "to", "the", "bank", "to", "deposit", "my", "paycheck."];
const S2 = ["The", "children", "played", "on", "the", "grassy", "bank", "of", "the", "river."];
function bankSentences(stepA, stepB, { context = true } = {}) {
  const a = sentence(12, 255, S1, { size: 27 }), b = sentence(760, 255, S2, { size: 27 });
  const ring = (p, step, d) => g({ step, anim: "draw", style: `--delay:${d}s;--dur:.5s` },
    rpath(`M${p[0] - 6},218 H${p[1] + 6} V272 H${p[0] - 6} Z`, { stroke: C.ml, strokeWidth: 2.6, roughness: 0.8 }));
  const ctx = (p, step, d) => g({ step, anim: "fade", style: `--delay:${d}s` }, `<rect x="${p[0] - 4}" y="222" width="${p[1] - p[0] + 8}" height="46" rx="4" fill="${PINK}"/>`);
  const link = (from, to, step, d, bend) => g({ step, anim: "draw", style: `--delay:${d}s;--dur:.6s` },
    arrow((from[0] + from[1]) / 2, 280, (to[0] + to[1]) / 2, 280, { bend, color: C.red, width: 2.2, head: 12 }));
  return {
    a, b,
    svgA: [...(context ? [ctx(a.pos[8], stepA + 1, 0), ctx(a.pos[10], stepA + 1, 0.1)] : []),
      g({ step: stepA, anim: "fade", tip: "*bank* as a **financial institution** – the context words *deposit* and *paycheck* give it away." }, a.svg, hit(10, 215, 730, 70)),
      ring(a.pos[6], context ? stepA + 1 : stepA, context ? 0.3 : 0.5),
      ...(context ? [link(a.pos[6], a.pos[8], stepA + 1, 0.6, 50), link(a.pos[6], a.pos[10], stepA + 1, 0.9, 90)] : [])],
    svgB: [...(context ? [ctx(b.pos[5], stepB + 1, 0), ctx(b.pos[9], stepB + 1, 0.1)] : []),
      g({ step: stepB, anim: "fade", tip: "*bank* as the **side of a river** – the context words *grassy* and *river* give it away." }, b.svg, hit(755, 215, 720, 70)),
      ring(b.pos[6], context ? stepB + 1 : stepB, context ? 0.3 : 0.5),
      ...(context ? [link(b.pos[6], b.pos[5], stepB + 1, 0.6, -60), link(b.pos[6], b.pos[9], stepB + 1, 0.9, 60)] : [])],
  };
}
function wordEmbedding() {
  resetSeed(431);
  const s = bankSentences(1, 3);
  const body = [
    g({ step: 1, anim: "pop" }, bankBuilding(375, 30)), ...s.svgA,
    g({ step: 3, anim: "pop" }, river(970, 30)), ...s.svgB,
    g({ step: 4, anim: "fade", style: "--delay:1.2s", tip: "Firth (1957): *'You shall know a word by the company it keeps.'* Word embeddings are learned from exactly these co-occurrences." },
      text(740, 390, "same word – the surrounding words reveal its meaning", { size: 22, fill: C.red, anchor: "middle" }), hit(380, 365, 720, 40)),
  ];
  figure({ name: "word_embedding", w: 1480, h: 410, outDir: OUT, title: "A word is known by the company it keeps",
    desc: "'bank' means a financial institution next to 'deposit' and 'paycheck', and a river bank next to 'grassy' and 'river'.", body: body.join("\n") });
}
function polysemy() {
  resetSeed(441);
  const s = bankSentences(1, 1, { context: false });
  const vec = (x, step, d) => g({ step, anim: "move", style: `--from:translate(0,-40px);--delay:${d}s`, tip: "The **static** word2vec/GloVe embedding of *bank* – learned once, used for every occurrence." },
    column(x, 368, 80, 370, "#c3fae8", [[402, "-0.237"], [442, "1.112"], [668, "-0.781"], [712, "-0.099"]], { size: 19, stroke: C.ml }), vdots(x + 40, 555));
  const cx0 = (s.a.pos[6][0] + s.a.pos[6][1]) / 2, cx1 = (s.b.pos[6][0] + s.b.pos[6][1]) / 2;
  const body = [
    g({ step: 1, anim: "pop" }, bankBuilding(375, 30)), g({ step: 1, anim: "pop" }, river(970, 30)), ...s.svgA, ...s.svgB,
    g({ step: 2, anim: "draw", style: "--dur:.5s" }, arrow(cx0, 292, cx0, 345, { head: 12 }), arrow(cx1, 292, cx1, 345, { head: 12 })),
    vec(cx0 - 40, 2, 0.4), vec(cx1 - 40, 2, 0.6),
    g({ step: 3, anim: "pop", tip: "**Problem of static embeddings:** one vector per word, regardless of context – both meanings of *bank* get the **same** vector.\nContextual embeddings (BERT) solve this." },
      rpath("M790,450 L770,490 L790,490 L775,525", { stroke: C.red, strokeWidth: 3.5, roughness: 0.6 }),
      text(790, 560, "=", { size: 40, anchor: "middle" }),
      text(790, 620, "same vector for\ntwo meanings", { size: 22, fill: C.red, anchor: "middle", lh: 1.25 }), hit(680, 440, 220, 220)),
  ];
  figure({ name: "polysemy", w: 1480, h: 760, outDir: OUT, title: "Static embeddings ignore context",
    desc: "Static word embeddings give 'bank' (financial institution) and 'bank' (river side) the same vector.", body: body.join("\n") });
}

// =====================================================================================
// shared: "model with a task" (input tokens → big model box → output table)
// =====================================================================================
const WORDS = ["Broken", "rear", "window", "while", "parked.", "Window", "splinter", "caused", "damage", "to", "other", "vehicle."];
function modelBox(x, y, w, h, task, step, tip) {
  // faint shallow network inside the box
  const cols = [x + w * 0.62, x + w * 0.76, x + w * 0.9], ys = n => [...Array(n)].map((_, i) => y + h * (0.2 + (0.6 * i) / (n - 1)));
  const L = [ys(5), ys(3), ys(5)];
  const edges = [0, 1].flatMap(c => L[c].flatMap(a => L[c + 1].map(b => `<path d="M${cols[c]},${a} L${cols[c + 1]},${b}" stroke="${C.dl}" stroke-width="1" opacity=".35"/>`)));
  const nodes = L.flatMap((col, c) => col.map(cy => `<circle cx="${cols[c]}" cy="${cy}" r="13" fill="#fff" stroke="${C.dl}" stroke-width="2" opacity=".8"/>`));
  return g({ step, anim: "grow", tip, style: `--origin:${x}px ${y + h / 2}px` },
    text(x + 10, y - 22, "MODEL", { font: "title", size: 24 }),
    box(x, y, w, h, 26, C.ai, { strokeWidth: 2.4 }), ...edges, ...nodes,
    text(x + 70, y + h / 2 - 30, task, { size: 34, lh: 1.5 }));
}
function outputTable(x, y, w, h, rows, step, tip, { head = ["Vocabulary", "Probability"], size = 32 } = {}) {
  return g({ step, anim: "fade", tip },
    text(x + 10, y - 22, "OUTPUT", { font: "title", size: 24 }),
    box(x, y, w, h, 24, GREYF, { strokeWidth: 2.2 }),
    text(x + 20, y + 52, head[0], { font: "title", size: 24 }), text(x + w - 20, y + 52, head[1], { font: "title", size: 24, anchor: "end" }),
    ...rows.map(([ry, word, prob, hl], i) => g({ step, anim: "pop", style: `--delay:${0.3 + i * 0.12}s` },
      word === "⋮" ? vdots(x + w / 2, ry) : [text(x + 40, ry, word, { size, fill: hl ? C.red : C.ink }), text(x + w - 40, ry, prob, { size, anchor: "end", fill: hl ? C.red : C.ink })])));
}

// =====================================================================================
// word2vec: training samples from a sliding window + the prediction task
// =====================================================================================
function word2vec() {
  resetSeed(451);
  const s = sentence(20, 160, WORDS, { size: 28 });
  const P = s.pos;
  const ringFor = (c, from, until, d = 0) => g({ step: from, anim: "fade", style: `--delay:${d}s`, extra: until ? `data-from="${from}" data-until="${until}"` : "" },
    rpath(`M${P[c - 2][0] - 8},118 H${P[c + 2][1] + 8} V178 H${P[c - 2][0] - 8} Z`, { stroke: C.red, strokeWidth: 2.4, roughness: 0.7 }),
    rpath(`M${P[c][0] - 5},123 H${P[c][1] + 5} V173 H${P[c][0] - 5} Z`, { stroke: C.dl, strokeWidth: 2.6, roughness: 0.7 }));
  const lw = k => WORDS[k].toLowerCase().replace(".", "");
  const pairs = (c, y0, step) => [c - 2, c - 1, c + 1, c + 2].map((k, i) => g({ step, anim: "pop", style: `--delay:${0.5 + i * 0.2}s`,
    tip: `Training sample: input **${lw(c)}** → target **${lw(k)}** (a neighbour within ±2 words).` },
    token(1330, y0 + i * 46, 100, 40, lw(c), { size: 20, fill: "#fff", stroke: C.ink, sw: 1.4 }),
    token(1436, y0 + i * 46, 100, 40, lw(k), { size: 20, fill: "#fff", stroke: C.red, sw: 1.4 })));
  const body = [
    g({ step: 1, anim: "fade", tip: `Example claim:\n*${CLAIM}*` }, s.svg, hit(15, 110, 1150, 80)),
    ringFor(2, 1, 1, 0.3), ringFor(3, 2, 2, 0.1), ringFor(4, 3, 0, 0.1),
    g({ step: 1, anim: "fade", style: "--delay:.5s" }, text(1432, 50, "Training samples", { font: "title", size: 24, anchor: "middle" }),
      text(1380, 88, "Input", { font: "title", size: 18, anchor: "middle" }), text(1486, 88, "Target", { font: "title", size: 18, anchor: "middle" })),
    g({ step: 1, anim: "draw", style: "--delay:.4s;--dur:.5s" }, arrow(1150, 160, 1300, 160, { head: 14 })),
    ...pairs(2, 105, 1),
    g({ step: 2, anim: "fade", tip: "The window **slides** over every word of every claim – millions of (input, target) pairs, no manual labels needed (**self-supervised**)." },
      text(600, 230, "→ the window slides one word further …", { size: 22, fill: C.red }), hit(590, 205, 470, 40)),
    ...pairs(3, 300, 2),
    g({ step: 3, anim: "fade", tip: "… and further, until every word has been the input once." },
      text(600, 275, "→ … and one more", { size: 22, fill: C.red }), hit(590, 250, 250, 40)),
    ...pairs(4, 495, 3),
    g({ step: 3, anim: "fade", style: "--delay:1.4s" }, text(1432, 700, "⋮", { size: 26, anchor: "middle" })),
    '<svg y="200" overflow="visible">',
    // the task
    g({ step: 4, anim: "fade", tip: "One training sample: the input word, as a one-hot vector." },
      text(20, 735, "INPUT", { font: "title", size: 24 }), token(10, 760, 380, 130, "window", { size: 40, fill: GREYF })),
    g({ step: 4, anim: "draw", style: "--delay:.3s;--dur:.4s" }, arrow(418, 825, 550, 825, { head: 14 })),
    modelBox(565, 560, 925, 530, "Task:\nPredict neighboring words", 4, "A **shallow neural network** (one hidden layer) learns to predict the neighbours of the input word."),
    g({ step: 5, anim: "draw", style: "--dur:.4s" }, arrow(1530, 825, 1660, 825, { head: 14 })),
    outputTable(1685, 580, 360, 500, [[700, "aa", "0"], [745, "aal", "0.001"], [790, "⋮"], [850, "broken", "0.9", true], [900, "⋮"], [960, "peace", "0"], [1010, "⋮"], [1060, "zucchini", "0.01"]],
      5, "The model outputs a probability for **every** vocabulary word to appear near *window*.\nTraining increases the probability of the true neighbour (*broken*)."),
    '</svg>',
  ];
  figure({ name: "word2vec", w: 2060, h: 1310, outDir: OUT, title: "word2vec: predict neighboring words",
    desc: "A sliding window creates (input, target) word pairs from the claim; a shallow neural network learns to predict the neighbours of a word.", body: body.join("\n") });
}

// =====================================================================================
// word2vec network (training and embedding extraction)
// =====================================================================================
function w2vNet(oy, [sOne, sEmb, sOut]) {
  const lbl = (x, y, s, sub) => text(x, y, `${s}_{${sub}}`, { size: 34 });
  const thin = (x1, y1, x2, y2) => `<path d="M${x1},${y1 + oy} L${x2},${y2 + oy}" stroke="${C.ink}" stroke-width="1.4"/>`;
  return [
    g({ step: sOne, anim: "fade", tip: "**One-hot vector** of the input word *window*: a 1 at its vocabulary position, 0 elsewhere (V = vocabulary size)." },
      lbl(14, 140 + oy, "1-hot", "(1 × V)"),
      column(10, 172 + oy, 95, 658, GREYF, [[222 + oy, "0"], [266 + oy, "0"], [640 + oy, "1", C.red], [790 + oy, "0"]], { size: 32 }),
      vdots(57, 445 + oy), vdots(57, 705 + oy),
      ...[[218, "aa"], [262, "aal"], [640, "window"], [790, "zucchini"]].map(([y, w]) => text(135, y + oy, w, { size: 30 })), hit(5, 100 + oy, 290, 740)),
    g({ step: sEmb, anim: "fade", tip: "**Embedding matrix** (V × E): one row of E numbers per vocabulary word. Multiplying the one-hot vector simply **selects the row** of the input word." },
      thin(105, 172, 340, 328), thin(105, 830, 340, 666), text(216, 500 + oy, "·", { size: 40, anchor: "middle" }),
      lbl(332, 285 + oy, "embedding matrix", "(V × E)"),
      `<rect x="340" y="${328 + oy}" width="268" height="338" fill="#e9ecef" stroke="${C.dl}" stroke-width="2"/>`,
      `<rect x="342" y="${565 + oy}" width="264" height="24" fill="${C.ml}" opacity=".85"/>`,
      thin(608, 328, 762, 298), thin(608, 666, 762, 690), text(698, 510 + oy, "=", { size: 36, anchor: "middle" }), hit(330, 250 + oy, 290, 430)),
    g({ step: sEmb, anim: "fade", style: "--delay:.4s", tip: "**Hidden layer** (1 × E): the row of *window* – E numbers (e.g. 300)." },
      lbl(694, 232 + oy, "hidden layer", "(1 × E)"),
      box(762, 288 + oy, 84, 410, 16, GREYF, { strokeWidth: 2 }),
      ...[338, 410, 658].map(y => circle(804, y + oy, 36, { strokeWidth: 1.6, roughness: 0.6 })), vdots(804, 530 + oy), hit(690, 200 + oy, 290, 500)),
    g({ step: sOut, anim: "fade", tip: "**Context matrix** (E × V) + softmax: turns the hidden layer into a probability for every vocabulary word." },
      thin(846, 298, 1000, 358), thin(846, 690, 1000, 626), text(920, 510 + oy, "·", { size: 40, anchor: "middle" }),
      lbl(1032, 305 + oy, "context matrix", "(E × V)"),
      `<rect x="1000" y="${358 + oy}" width="338" height="268" fill="#e9ecef" stroke="${C.ink}" stroke-width="2"/>`,
      thin(1338, 358, 1588, 180), thin(1338, 626, 1588, 820), text(1468, 500 + oy, "=", { size: 36, anchor: "middle" }), hit(990, 270 + oy, 360, 370)),
    g({ step: sOut, anim: "fade", style: "--delay:.4s", tip: "**Output layer**: predicted probability of each word being a neighbour of *window*." },
      lbl(1525, 140 + oy, "output layer", "(1 × V)"),
      column(1588, 172 + oy, 95, 658, GREYF, [[222 + oy, "0"], [266 + oy, "0.001"], [370 + oy, "0.01"], [598 + oy, "0.4"], [790 + oy, "0.01"]], { size: 28 }),
      vdots(1635, 310 + oy), vdots(1635, 470 + oy), vdots(1635, 715 + oy),
      ...[[218, "aa"], [262, "aal"], [366, "broken"], [594, "peace"], [790, "zucchini"]].map(([y, w]) => text(1712, y + oy, w, { size: 30 })), hit(1520, 100 + oy, 330, 740)),
  ];
}
function word2vecTraining() {
  resetSeed(461);
  const s = sentence(20, 42, WORDS, { size: 30 });
  const P = s.pos;
  const col = (x, vals, color, step, tip, d = 0) => g({ step, anim: "fade", tip, style: `--delay:${d}s` },
    column(x, 172, 95, 658, "#fff5f5", vals.map(([y, v]) => [y, v, color]), { size: 28, stroke: C.red }),
    vdots(x + 47, 310), vdots(x + 47, 470), vdots(x + 47, 715),
    ...[[218, "aa"], [262, "aal"], [366, "broken"], [594, "peace"], [790, "zucchini"]].map(([y, w]) => text(x + 128, y, w, { size: 30 })));
  const body = [
    g({ step: 1, anim: "fade", tip: "Training sample: input *window*, target *broken* (a neighbour within the window)." }, s.svg,
      rpath(`M${P[0][0] - 8},4 H${P[4][1] + 8} V58 H${P[0][0] - 8} Z`, { stroke: C.red, strokeWidth: 2.2, roughness: 0.7 }),
      rpath(`M${P[2][0] - 5},8 H${P[2][1] + 5} V54 H${P[2][0] - 5} Z`, { stroke: C.dl, strokeWidth: 2.4, roughness: 0.7 }), hit(10, 0, 1150, 65)),
    ...w2vNet(0, [1, 2, 3]),
    g({ step: 4, anim: "fade", style: "--delay:.1s" }, text(1890, 505, "vs.", { size: 26, anchor: "middle" })),
    g({ step: 4, anim: "fade" }, text(1955, 140, "target_{(1 × V)}", { size: 34 })),
    col(1968, [[222, "0"], [266, "0"], [370, "1"], [598, "0"], [790, "0"]], C.ink, 4, "**Target**: the true neighbour *broken* (one-hot)."),
    g({ step: 4, anim: "fade", style: "--delay:.5s" }, text(2290, 505, "→", { size: 30, anchor: "middle" }), text(2330, 140, "error_{(1 × V)}", { size: 34 }),
      text(2335, 105, "target − output", { size: 18, fill: C.red })),
    col(2340, [[222, "0"], [266, "-0.001"], [370, "0.99"], [598, "-0.4"], [790, "-0.01"]], C.red, 4,
      "**Error** = target − output: large for *broken* (should be 1, is 0.01) and for *peace* (should be 0, is 0.4).", 0.5),
    g({ step: 5, anim: "draw", style: "--dur:1.2s", tip: "**Backpropagation**: the error is sent back through the network and both matrices are nudged so that the next prediction is a bit better. Repeated for millions of word pairs." },
      curve([[2388, 850], [1900, 925], [1200, 915], [480, 870], [470, 690]], { stroke: C.red, strokeWidth: 2.6, roughness: 0.8 }),
      line(470, 690, 456, 712, { stroke: C.red, strokeWidth: 2.6 }), line(470, 690, 486, 710, { stroke: C.red, strokeWidth: 2.6 }),
      curve([[1330, 921], [1185, 905], [1170, 650]], { stroke: C.red, strokeWidth: 2.6, roughness: 0.8 }),   // branch to the context matrix
      line(1170, 650, 1156, 672, { stroke: C.red, strokeWidth: 2.6 }), line(1170, 650, 1186, 671, { stroke: C.red, strokeWidth: 2.6 }),
      text(1250, 945, "backpropagation: update embedding and context matrix", { size: 24, fill: C.red, anchor: "middle" }), hit(450, 840, 1950, 120)),
  ];
  figure({ name: "word2vec_training", w: 2590, h: 960, outDir: OUT, title: "Training word2vec",
    desc: "One-hot input times embedding matrix gives the hidden layer, times context matrix the output probabilities; the error to the target updates both matrices.", body: body.join("\n") });
}
function word2vecEmbedding() {
  resetSeed(471);
  const oy = -95;
  const body = [
    ...w2vNet(oy, [1, 1, 1]),
    g({ step: 2, anim: "draw", style: "--dur:.7s" }, circle(474, 482, 320, { stroke: C.ml, strokeWidth: 3, roughness: 0.9 })),
    g({ step: 3, anim: "draw", style: "--dur:.6s" }, line(546, 642, 975, 865, { stroke: C.ml, strokeWidth: 3, roughness: 0.6 })),
    g({ step: 3, anim: "grow", style: "--origin:968px 1180px", tip: "The **word embedding** of *window*: its row of the trained embedding matrix (E numbers). The context matrix is thrown away after training." },
      circle(968, 1180, 610, { stroke: C.ml, strokeWidth: 3, roughness: 0.9, fill: "#fff", fillStyle: "solid" }),
      text(740, 1170, "x_{(E × 1)}  =", { size: 34 }),
      column(930, 890, 100, 580, "#c3fae8", [[940, "0.12"], [990, "-0.83"], [1040, "0.41"], [1380, "1.07"], [1430, "-0.26"]], { size: 24, stroke: C.ml }),
      vdots(980, 1200)),
    g({ step: 3, anim: "fade", style: "--delay:.6s" }, text(968, 1545, "word embedding for “window”", { size: 32, fill: C.ml, anchor: "middle" })),
  ];
  figure({ name: "word2vec_embedding", w: 2130, h: 1570, outDir: OUT, title: "Word embeddings are a by-product of training",
    desc: "The word embedding of 'window' is its row of the trained embedding matrix.", body: body.join("\n") });
}

// =====================================================================================
// king − man + woman ≈ queen (idea: Jay Alammar, The Illustrated Word2vec)
// =====================================================================================
function kingAnalogy() {
  resetSeed(481);
  const P = { man: [190, 470], woman: [370, 405], king: [300, 215], queen: [482, 152] };
  const others = { prince: [250, 275], princess: [430, 225], boy: [110, 560], girl: [330, 530], car: [610, 500], claim: [650, 420] };
  const dot = (name, [x, y], col, step, d, tip) => g({ step, anim: "pop", style: `--delay:${d}s`, tip },
    `<circle cx="${x}" cy="${y}" r="9" fill="${col}"/>`, text(x + 16, y + 8, name, { size: 26, fill: col }), hit(x - 12, y - 20, 120, 40));
  // illustrative 40-d vectors (values made up so that king − man + woman ≈ queen)
  let s = 7; const rnd = () => ((s = (s * 16807) % 2147483647) / 2147483647) * 2 - 1;
  const D = 40, man = [...Array(D)].map(rnd), gender = [...Array(D)].map(() => rnd() * 0.8), royal = [...Array(D)].map(() => rnd() * 0.8);
  const woman = man.map((v, i) => v + gender[i]), king = man.map((v, i) => v + royal[i]), queen = king.map((v, i) => v + gender[i] + rnd() * 0.45);
  const calc = king.map((v, i) => v - man[i] + woman[i]);
  const colr = v => { const a = Math.max(-1, Math.min(1, v / 1.4)); return a >= 0 ? `rgba(224,49,49,${(a * 0.9 + 0.05).toFixed(2)})` : `rgba(25,113,194,${(-a * 0.9 + 0.05).toFixed(2)})`; };
  const strip = (y, label, vec, step, d) => g({ step, anim: "fade", style: `--delay:${d}s` },
    text(990, y + 24, label, { size: 24, anchor: "end", fill: C.red }),
    ...vec.map((v, i) => `<rect x="${1005 + i * 11}" y="${y}" width="10" height="34" fill="${colr(v)}"/>`));
  const body = [
    g({ tip: "Word embeddings place words in a vector space; directions carry meaning (here projected to 2 dimensions)." }, hit(20, 60, 720, 520)),
    ...Object.entries(others).map(([n, p], i) => dot(n, p, "#adb5bd", 1, 0.1 + i * 0.08, "Every word of the vocabulary is a point in the embedding space.")),
    ...["man", "woman", "king"].map((n, i) => dot(n, P[n], C.ink, 1, 0.6 + i * 0.15, `Embedding of **${n}**`)),
    g({ step: 2, anim: "draw", style: "--dur:.8s", tip: "**woman − man**: the direction from *man* to *woman* encodes 'gender'." },
      arrow(P.man[0] + 10, P.man[1] - 4, P.woman[0] - 12, P.woman[1] + 4, { color: C.red, width: 3, head: 14 })),
    g({ step: 2, anim: "fade", style: "--delay:.6s" }, text(262, 482, "woman − man", { size: 20, fill: C.red, extra: 'transform="rotate(-20 262 482)"' })),
    g({ step: 3, anim: "move", style: "--from:translate(-110px,255px);--dur:1.4s", tip: "Adding the same direction to **king** …" },
      arrow(P.king[0] + 10, P.king[1] - 4, P.queen[0] - 12, P.queen[1] + 4, { color: C.red, width: 3, head: 14 })),
    dot("queen", P.queen, C.dl, 3, 1.4, "… lands next to **queen**: the most similar word to king − man + woman."),
    g({ step: 4, anim: "fade", tip: "In the notebook: `glove.most_similar(positive=['king', 'woman'], negative=['man'])` returns *queen* first." },
      text(370, 50, "king − man + woman ≈ queen", { font: "math", size: 36, fill: C.red, anchor: "middle" }), hit(140, 15, 470, 50)),
    g({ step: 5, anim: "fade", tip: "The same arithmetic on all dimensions: each cell is one dimension (red = positive, blue = negative). The computed vector looks almost like *queen*. Illustrative values." },
      text(1225, 50, "all dimensions (illustrative)", { size: 22, fill: C.grey, anchor: "middle" }), hit(780, 70, 900, 330)),
    strip(90, "king", king, 5, 0.1), strip(150, "man", man, 5, 0.2), strip(210, "woman", woman, 5, 0.3),
    strip(290, "king − man + woman", calc, 5, 0.5), strip(350, "queen", queen, 5, 0.7),
  ];
  figure({ name: "king-analogy-viz", w: 1460, h: 590, outDir: OUT, title: "king − man + woman ≈ queen",
    desc: "Vector arithmetic with word embeddings: adding the man→woman direction to king lands near queen.", body: body.join("\n") });
}

// =====================================================================================
// BERT input embeddings (after Devlin et al. 2019, Fig. 2)
// =====================================================================================
function embeddingTypes() {
  resetSeed(491);
  const T = ["[CLS]", "broken", "rear", "window", "while", "park", "##ed", "[SEP]", "glass", "splinter", "##s", "[SEP]"];
  const X = i => 200 + i * 92, CW = 84;
  const rowLbl = (y, s, step, tip) => g({ step, anim: "fade", tip }, text(20, y, s, { font: "title", size: 19, lh: 1.2 }), hit(10, y - 25, 170, 55));
  const cell = (i, y, label, fill, stroke, step, d, size = 22) => g({ step, anim: "pop", style: `--delay:${d}s` },
    box(X(i), y, CW, 50, 8, fill, { stroke, strokeWidth: 1.6, roughness: 0.6 }), text(X(i) + CW / 2, y + 33, label, { size, anchor: "middle" }));
  const plus = (y, step) => g({ step, anim: "fade" }, ...T.map((_, i) => text(X(i) + CW / 2, y, "+", { font: "title", size: 26, anchor: "middle" })));
  const body = [
    rowLbl(60, "Input", 1, "WordPiece **tokens**: rare words are split into sub-words (*park ##ed*). **[CLS]** starts the input, **[SEP]** ends each sentence."),
    ...T.map((t, i) => cell(i, 30, t, "#ffc9c9", "#c92a2a", 1, i * 0.05, t.length > 6 ? 17 : 21)),
    g({ step: 1, anim: "draw" }, line(20, 105, 1290, 105, { strokeWidth: 2.4, roughness: 0.4 })),
    rowLbl(150, "Token\nEmbeddings", 2, "**Token embeddings**: a learned vector per vocabulary token (like word2vec)."),
    ...T.map((t, i) => cell(i, 128, `E_{${t}}`, "#fff3bf", "#e67700", 2, i * 0.05, t.length > 6 ? 15 : 19)),
    plus(212, 3),
    rowLbl(255, "Segment\nEmbeddings", 3, "**Segment embeddings**: E_A for tokens of sentence A, E_B for sentence B – BERT knows which sentence a token belongs to."),
    ...T.map((_, i) => cell(i, 233, i <= 7 ? "E_{A}" : "E_{B}", i <= 7 ? "#b2f2bb" : "#8ce99a", "#2b8a3e", 3, i * 0.05, 24)),
    plus(317, 4),
    rowLbl(360, "Position\nEmbeddings", 4, "**Position embeddings**: one vector per position – the model knows the word order."),
    ...T.map((_, i) => cell(i, 338, `E_{${i}}`, GREYF, C.ink, 4, i * 0.05, 24)),
    g({ step: 5, anim: "fade", tip: "The three vectors are **added** element-wise: one input embedding per token, which then passes through the transformer layers." },
      text(745, 450, "= input embedding of each token (sum of the three)", { size: 24, fill: C.dl, anchor: "middle" }), hit(300, 425, 900, 40)),
  ];
  figure({ name: "embedding_types", w: 1300, h: 475, outDir: OUT, title: "BERT input embeddings",
    desc: "BERT's input embedding is the sum of token, segment and position embeddings.", body: body.join("\n") });
}

// =====================================================================================
// attention: how strongly one token attends to the others
// =====================================================================================
function attention() {
  resetSeed(501);
  const W = WORDS.map(w => w.toLowerCase().replace(".", ""));
  const Y = i => 140 + i * 74;
  const QUERIES = [ // [query index, weights per key] – illustrative
    [4, [0.03, 0.05, 0.22, 0.24, 0.06, 0.04, 0.03, 0.04, 0.05, 0.02, 0.06, 0.16]],     // parked
    [8, [0.06, 0.02, 0.12, 0.02, 0.03, 0.10, 0.20, 0.18, 0.05, 0.02, 0.04, 0.16]],     // damage
    [6, [0.26, 0.05, 0.06, 0.07, 0.03, 0.17, 0.03, 0.15, 0.15, 0.01, 0.01, 0.01]],     // splinter
  ];
  const body = [
    ...W.map((w, i) => g({ tip: `Token **${w}**` }, token(12, Y(i) - 32, 190, 62, w, { size: 32, fill: GREYF }), token(585, Y(i) - 32, 190, 62, w, { size: 32, fill: GREYF }))),
    g({ tip: "Each token **attends** to all tokens of the sequence. The line width shows the attention weight (illustrative values)." }, hit(205, 100, 375, 880)),
  ];
  QUERIES.forEach(([q, ws], k) => {
    const step = k + 1, last = k === QUERIES.length - 1;
    body.push(g({ step, anim: "fade", extra: last ? "" : `data-from="${step}" data-until="${step}"` },
      rpath(`M10,${Y(q) - 36} H206 V${Y(q) + 34} H10 Z`, { stroke: C.ml, strokeWidth: 3, roughness: 0.8 }),
      ...ws.map((wt, i) => g({ step, anim: "draw", style: `--delay:${0.1 + i * 0.05}s;--dur:.5s`, tip: `attention of **${W[q]}** on **${W[i]}**: ${(wt * 100).toFixed(0)} %` },
        `<path d="M212,${Y(q)} L575,${Y(i)}" stroke="${C.ml}" stroke-width="${(1 + wt * 30).toFixed(1)}" opacity="${Math.min(1, 0.25 + wt * 3).toFixed(2)}" stroke-linecap="round"/>`))));
  });
  body.push(g({ step: 3, anim: "fade", style: "--delay:.9s", tip: "*splinter* attends most to *broken* and *window*: they explain what the splinter is." },
    text(395, 34, "High attention\non ‘broken’", { size: 24, anchor: "middle", lh: 1.2 }),
    arrow(378, 82, 412, 305, { bend: 30, color: C.red, width: 2, head: 12 })));
  body.push(g({ step: 3, anim: "fade", style: "--delay:1.1s", tip: "Filler words like *to* get little attention." },
    text(370, 1010, "Low attention\non ‘to’", { size: 24, anchor: "middle", lh: 1.2 }),
    arrow(350, 960, 400, 720, { bend: 20, color: C.red, width: 2, head: 12 })));
  figure({ name: "attention", w: 790, h: 1060, outDir: OUT, title: "Attention",
    desc: "Attention weights of one token on all tokens of the claim; click to see the attention of 'parked', 'damage' and 'splinter'.", body: body.join("\n") });
}

// =====================================================================================
// BERT pre-training tasks: masked language model and next sentence prediction
// =====================================================================================
function bertMlm() {
  resetSeed(511);
  const T = ["[CLS]", "broken", "rear", "window", "while", "parked", "[SEP]"];
  const Y = i => 178 + i * 114;
  const body = [
    g({ step: 1, anim: "fade", tip: "First sentence of the example claim." }, text(28, 45, "Broken rear window while parked.", { size: 32 }), hit(20, 10, 600, 50)),
    g({ step: 2, anim: "fade" }, text(28, 145, "INPUT", { font: "title", size: 24 })),
    ...T.map((t, i) => g({ step: 2, anim: "pop", style: `--delay:${i * 0.08}s`, tip: i === 3 ? "15 % of the tokens are replaced by **[MASK]** – here *window*." : `Input token **${t}**` },
      token(14, Y(i), 282, 92, i === 3 ? "" : t, { size: 34 }),
      i === 3 ? [g({ extra: 'data-from="2" data-until="2"' }, text(155, Y(i) + 58, "window", { size: 34, anchor: "middle" })),
        g({ step: 3, anim: "pop", style: "--delay:.2s" }, text(155, Y(i) + 58, "[MASK]", { size: 34, anchor: "middle", fill: C.red }))] : "",
      g({ step: 2, anim: "draw", style: `--delay:${0.4 + i * 0.06}s;--dur:.3s` }, arrow(312, Y(i) + 46, 445, Y(i) + 46, { head: 13 })))),
    modelBox(472, 190, 1178, 760, "Task:\nPredict masked word", 3, "BERT reads the whole sentence **in both directions** and predicts the masked token from its left and right context."),
    g({ step: 4, anim: "draw", style: "--dur:.4s" }, arrow(1676, 592, 1808, 592, { head: 14 })),
    outputTable(1832, 192, 360, 760, [[325, "aa", "0.02"], [372, "aal", "0"], [435, "⋮"], [527, "peace", "0"], [668, "window", "0.87", true], [772, "⋮"], [906, "zucchini", "0.009"]],
      4, "Probability of every vocabulary word for the masked position – *window* wins (0.87)."),
  ];
  figure({ name: "bert_mlm", w: 2210, h: 970, outDir: OUT, title: "BERT pre-training: masked language model",
    desc: "BERT predicts the masked token 'window' in 'Broken rear [MASK] while parked.'", body: body.join("\n") });
}
function bertNsp() {
  resetSeed(521);
  const T = ["[CLS]", "broken", "rear", "[MASK]", "while", "parked", "[SEP]", "window", "splinter", "caused", "damage", "to", "other", "vehicle", "[SEP]"];
  const Y = i => 155 + i * 73.5;
  const special = t => t.startsWith("[") && t !== "[MASK]";
  const mid = (a, b) => (Y(a) + Y(b)) / 2 + 31;
  const body = [
    g({ step: 1, anim: "fade", tip: `The full claim: two consecutive sentences.\n*${CLAIM}*` }, text(140, 45, CLAIM, { size: 32 }), hit(130, 10, 1460, 50)),
    g({ step: 2, anim: "fade" }, text(140, 128, "INPUT", { font: "title", size: 24 })),
    ...T.map((t, i) => g({ step: 2, anim: "pop", style: `--delay:${i * 0.05}s`, tip: special(t) ? (t === "[CLS]" ? "**[CLS]**: its output vector is used for the next-sentence decision." : "**[SEP]** separates the sentences.") : `Token **${t}** (sentence ${i < 6 ? "A" : "B"})` },
      token(128, Y(i), 190, 62, t, { size: 30, ink: special(t) ? C.red : C.ink }),
      g({ step: 2, anim: "draw", style: `--delay:${0.3 + i * 0.04}s;--dur:.3s` }, arrow(334, Y(i) + 31, 466, Y(i) + 31, { head: 12 })))),
    g({ step: 2, anim: "fade", style: "--delay:.8s", tip: "**Sentence A** and **sentence B** – 50 % of the training pairs are real consecutive sentences, 50 % random ones." },
      linearPath([[118, Y(1) + 31], [90, Y(1) + 31], [90, Y(5) + 31], [118, Y(5) + 31]], { strokeWidth: 1.6 }),
      text(42, mid(1, 5), "Sentence A", { font: "title", size: 22, anchor: "middle", extra: `transform="rotate(-90 42 ${mid(1, 5)})"` }),
      linearPath([[118, Y(7) + 31], [90, Y(7) + 31], [90, Y(13) + 31], [118, Y(13) + 31]], { strokeWidth: 1.6 }),
      text(42, mid(7, 13), "Sentence B", { font: "title", size: 22, anchor: "middle", extra: `transform="rotate(-90 42 ${mid(7, 13)})"` }), hit(20, Y(1), 100, Y(13) - Y(1) + 60)),
    modelBox(506, 170, 1178, 1068, "Task:\nPredict whether Sentence B\nfollows Sentence A", 3, "BERT learns relationships **between** sentences – useful for question answering and inference."),
    g({ step: 4, anim: "draw", style: "--dur:.4s" }, arrow(1710, 736, 1842, 736, { head: 14 })),
    g({ step: 4, anim: "fade", tip: "B really follows A → **isNext** with probability 0.94." },
      text(1876, 635, "OUTPUT", { font: "title", size: 24 }), box(1864, 658, 362, 150, 24, GREYF, { strokeWidth: 2.2 }),
      text(1902, 718, "isNext", { size: 32, fill: C.red }), text(2190, 718, "0.94", { size: 32, fill: C.red, anchor: "end" }),
      text(1902, 776, "notNext", { size: 32 }), text(2190, 776, "0.06", { size: 32, anchor: "end" })),
  ];
  figure({ name: "bert_nsp", w: 2240, h: 1260, outDir: OUT, title: "BERT pre-training: next sentence prediction",
    desc: "BERT predicts whether 'Window splinter caused damage to other vehicle.' follows 'Broken rear window while parked.'", body: body.join("\n") });
}

// =====================================================================================
// vectors: angle between SBERT embeddings (values from the notebook: α = 34°, β = 70°)
// =====================================================================================
function vectors() {
  resetSeed(531);
  const O = [68, 625], A = { x1: 48, x2: 82, x3: 12 }, Lg = { x1: 470, x2: 470, x3: 560 };
  const end = k => [O[0] + Lg[k] * Math.cos(A[k] * Math.PI / 180), O[1] - Lg[k] * Math.sin(A[k] * Math.PI / 180)];
  const arc = (a1, a2, r, col) => { const p = a => [O[0] + r * Math.cos(a * Math.PI / 180), O[1] - r * Math.sin(a * Math.PI / 180)];
    const [x1, y1] = p(a1), [x2, y2] = p(a2); return `<path d="M${x1.toFixed(1)},${y1.toFixed(1)} A${r},${r} 0 0 0 ${x2.toFixed(1)},${y2.toFixed(1)}" stroke="${col}" stroke-width="2" fill="none"/>`; };
  const vec = (k, col, step, label, tip) => { const [x, y] = end(k);
    return g({ step, anim: "draw", style: "--dur:.8s", tip }, arrow(O[0], O[1], x, y, { color: col, width: 2.4, head: 14 }),
      `<circle cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="6" fill="${col}"/>`, text(x + 14, y + 10, label, { font: "math", size: 30, fill: col }), hit(x - 15, y - 25, 70, 45)); };
  const body = [
    g({ step: 1, anim: "draw", style: "--dur:.8s", tip: "SBERT embeddings have 384 dimensions – here projected onto 2 for illustration." },
      arrow(O[0], O[1] + 5, O[0], 85, { width: 4, head: 16 }), arrow(O[0] - 5, O[1], 712, O[1], { width: 4, head: 16 })),
    g({ step: 1, anim: "fade" }, text(30, 245, "Component 2", { size: 26, anchor: "middle", extra: 'transform="rotate(-90 30 245)"' }), text(815, 672, "Component 1", { size: 26, anchor: "end" })),
    vec("x1", C.ml, 2, "x_{1}", "*Broken rear window while parked. Window splinter caused damage to other vehicle.*"),
    vec("x2", C.ml, 2, "x_{2}", "*Back window unexpectedly broke. Pieces of glass flew out and scratched the paint on a neighboring vehicle.*"),
    g({ step: 2, anim: "fade", style: "--delay:.6s" }, text(325, 158, "Auto Liability\nInsurance", { size: 22, fill: C.ml, anchor: "middle", lh: 1.2 })),
    g({ step: 3, anim: "fade", tip: "α = 34°: cos(α) = 0.83 – **semantically similar** (both claims: broken car window damaging another vehicle)." },
      arc(A.x1, A.x2, 260, C.ml), text(182, 362, "α = 34°", { size: 24, fill: C.ml, anchor: "middle" }), hit(130, 330, 110, 60)),
    vec("x3", C.red, 4, "x_{3}", "*Someone broke into the apartment and stole $5000 from the wallet that was placed in there.*"),
    g({ step: 4, anim: "fade", style: "--delay:.6s" }, text(720, 465, "Theft\nInsurance", { size: 22, fill: C.red, anchor: "middle", lh: 1.2 })),
    g({ step: 5, anim: "fade", tip: "β = 70°: cos(β) = 0.34 – **semantically distant** (although both mention something *broke*)." },
      arc(A.x3, A.x2, 200, C.red), text(150, 560, "β = 70°", { size: 24, fill: C.red }), hit(120, 500, 200, 90)),
  ];
  figure({ name: "vectors", w: 830, h: 690, outDir: OUT, title: "Angles between claim embeddings",
    desc: "Two auto liability claims are 34° apart, the theft claim is 70° away.", body: body.join("\n") });
}

// =====================================================================================
// bertopic2: the BERTopic pipeline
// =====================================================================================
function bertopic() {
  resetSeed(541);
  const STEPS = [["Vectorize Claims", C.ai, C.ink, "**Embed**: SBERT turns every claim into a 384-dimensional vector."],
    ["Reduce Vector\nDimension", C.ml, C.ink, "**Reduce**: UMAP compresses the vectors to a few dimensions while keeping neighbourhoods."],
    ["Cluster Vectors\ninto Topics", C.dl, "#fff", "**Cluster**: HDBSCAN finds dense groups of claims = topics (outliers get topic −1)."],
    ["Tokenize\nTopic Words", "#04594b", "#fff", "**Tokenize**: a CountVectorizer counts the words of all claims in a topic (bag-of-words per topic)."],
    ["Weigh Tokens", "#062b24", "#fff", "**Weigh**: class-based tf-idf (c-TF-IDF) – words frequent in one topic but rare in the others become its keywords."]];
  const Y = [318, 508, 698, 878, 1060], CX = 625;
  const TOP = [["vehicle", "dent", "window", "damage"], ["theft", "treasure", "broke", "jewelry"], ["water", "property", "flood", "basement"]];
  const TC = [C.red, C.ml, C.dl], W8 = [[1, 0.35, 0.45, 1], [1, 0.35, 0.9, 0.35], [0.35, 0.35, 1, 0.35]];
  const body = [
    g({ step: 1, anim: "fade", tip: "Input: the claim descriptions of the corpus." }, text(290, 42, "Insurance Claims", { size: 32, anchor: "middle" }),
      arrow(460, 38, 570, 85, { bend: -20, head: 12 }),
      ...[0, 1, 2, 3].map(k => rpath(`M${545 + k * 14},${110 - k * 4} L${640 + k * 14},${100 - k * 4} L${662 + k * 14},${230 - k * 4} L${567 + k * 14},${240 - k * 4} Z`, { fill: "#fff", fillStyle: "solid", strokeWidth: 1.4, roughness: 0.5 })),
      ...[0, 1, 2, 3, 4].map(k => line(605, 125 + k * 16, 668, 117 + k * 16, { strokeWidth: 1, roughness: 0.3 })), hit(140, 10, 560, 240)),
  ];
  STEPS.forEach(([label, fill, ink, tip], i) => {
    body.push(g({ step: i + 1, anim: "move", tip, style: "--from:translate(-40px,0)" },
      box(10, Y[i], 460, 128, 4, fill, { strokeWidth: 1.6 }),
      text(240, Y[i] + 64 + (label.includes("\n") ? -12 : 12), label, { font: "title", size: 32, anchor: "middle", fill: ink, lh: 1.25 })));
    if (i < 4) body.push(g({ step: i + 2, anim: "fade" }, arrow(58, Y[i] + 134, 58, Y[i + 1] - 6, { head: 10, color: C.dl, width: 1.6 }), arrow(410, Y[i] + 134, 410, Y[i + 1] - 6, { head: 10, color: C.dl, width: 1.6 })));
  });
  const bracket = (x, y, h) => `<path d="M${x + 8},${y} H${x} V${y + h} H${x + 8} M${x + 62},${y} H${x + 70} V${y + h} H${x + 62}" stroke="${C.ink}" stroke-width="1.4" fill="none"/>`;
  body.push(g({ step: 1, anim: "fade", style: "--delay:.4s", tip: STEPS[0][3] }, arrow(CX, 252, CX, 300, { head: 10, color: C.ml }), bracket(CX - 35, 318, 170),
    text(CX, 340, "0.3\n-0.2\n1.2\n-0.7\n-0.1\n-1.3\n0.8\n-0.9", { size: 15, anchor: "middle", lh: 1.3 }), hit(CX - 40, 315, 80, 175)));
  body.push(g({ step: 2, anim: "fade", tip: STEPS[1][3] }, arrow(CX, 495, CX, 538, { head: 10, color: C.ml }), bracket(CX - 35, 548, 68),
    text(CX, 570, "0.4\n-0.1\n1.1", { size: 15, anchor: "middle", lh: 1.3 }), hit(CX - 40, 545, 80, 75)));
  const pts = [[575, 712, 0], [598, 705, 0], [585, 728, 0], [605, 722, 0], [660, 725, 2], [672, 745, 2], [655, 750, 2], [598, 772, 1], [615, 780, 1], [632, 790, 1], [606, 795, 1]];
  body.push(g({ step: 3, anim: "fade", tip: STEPS[2][3] }, arrow(CX, 625, CX, 668, { head: 10, color: C.ml }),
    line(548, 680, 548, 820, { strokeWidth: 1.4 }), line(548, 820, 705, 845, { strokeWidth: 1.4 }), line(548, 820, 715, 790, { strokeWidth: 1.4 }),
    `<ellipse cx="592" cy="716" rx="32" ry="20" fill="${PINK}" stroke="${C.red}" stroke-width="1"/>`,
    `<ellipse cx="663" cy="738" rx="18" ry="30" fill="#c3fae8" stroke="${C.dl}" stroke-width="1" transform="rotate(-30 663 738)"/>`,
    `<ellipse cx="612" cy="783" rx="38" ry="22" fill="#e6fcf5" stroke="${C.ml}" stroke-width="1"/>`,
    ...pts.map(([x, y, c]) => `<circle cx="${x}" cy="${y}" r="3.5" fill="${TC[c]}"/>`), hit(545, 670, 175, 180)));
  const words = (y0, step, weighted) => g({ step, anim: "fade", tip: STEPS[step - 1][3] },
    ...TOP.flatMap((ws, c) => ws.map((w, r) => text(548 + c * 80, y0 + r * 21, w, { size: weighted ? 18 : 16, anchor: "middle", fill: TC[c],
      extra: weighted ? `opacity="${W8[c][r]}"` : "" }))), ...[0, 1, 2].map(c => text(548 + c * 80, y0 + 92, "⋮", { size: 14, anchor: "middle", fill: TC[c] })),
    hit(500, y0 - 20, 270, 120));
  body.push(g({ step: 4, anim: "fade" }, arrow(CX, 830, CX, 880, { head: 10, color: C.ml })), words(908, 4, false));
  body.push(g({ step: 5, anim: "fade" }, arrow(CX, 1010, CX, 1052, { head: 10, color: C.ml })), words(1088, 5, true));
  figure({ name: "bertopic2", w: 780, h: 1210, outDir: OUT, title: "BERTopic pipeline",
    desc: "BERTopic: embed claims, reduce dimensions, cluster into topics, tokenize and weigh topic words.", body: body.join("\n") });
}

aiMlDl({ name: "ai_ml_dl_nlp", outDir: OUT, nlp: true });
claimsProcessing();
linguisticDomains();
tfFigures();
wordEmbedding();
polysemy();
word2vec();
word2vecTraining();
word2vecEmbedding();
kingAnalogy();
embeddingTypes();
attention();
bertMlm();
bertNsp();
vectors();
bertopic();

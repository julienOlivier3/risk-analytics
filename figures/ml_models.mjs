// Interactive figures for module 1 (ML) – model chapter.  Run:  node figures/ml_models.mjs
import path from "node:path";
import { fileURLToPath } from "node:url";
import { C, arrow, curve, figure, g, hat, hit, line, resetSeed, rpath, text } from "./lib.mjs";
import { CAR_COLORS as K, branch, car, node, tag } from "./icons.mjs";

const OUT = path.join(path.dirname(fileURLToPath(import.meta.url)), "..", "1_ml", "img");
const fmt = v => (v > 0 ? "+" : v < 0 ? "−" : "") + Math.abs(v).toFixed(2);
const mean = a => a.reduce((s, v) => s + v, 0) / a.length;

// The 15 training cars used by all tree figures (price in $k; age in years; mileage in miles).
const CARS = {
  a1: { type: "sedan", color: K.red, price: 21, age: 2, miles: 18000, fuel: "petrol" },
  a2: { type: "pickup", color: K.red, price: 23, age: 3, miles: 35000, fuel: "petrol" },
  a3: { type: "van", color: K.lilac, price: 20, age: 1, miles: 12000, fuel: "diesel" },
  a4: { type: "van", color: K.lilac, price: 37, age: 2, miles: 9000, fuel: "diesel" },
  b1: { type: "suv", color: K.blue, price: 17, age: 5, miles: 42000, fuel: "diesel" },
  b2: { type: "suv", color: K.blue, price: 18, age: 4, miles: 30000, fuel: "diesel" },
  b3: { type: "suv", color: K.red, price: 21, age: 5, miles: 25000, fuel: "petrol" },
  b4: { type: "van", color: K.lilac, price: 17, age: 6, miles: 48000, fuel: "petrol" },
  c1: { type: "suv", color: K.red, price: 15, age: 5, miles: 62000, fuel: "petrol" },
  c2: { type: "sedan", color: K.grey, price: 11, age: 7, miles: 80000, fuel: "petrol" },
  c3: { type: "suv", color: K.red, price: 5, age: 12, miles: 150000, fuel: "petrol" },
  c4: { type: "pickup", color: K.red, price: 7, age: 10, miles: 110000, fuel: "petrol" },
  c5: { type: "pickup", color: K.red, price: 6, age: 11, miles: 130000, fuel: "petrol" },
  c6: { type: "sedan", color: K.orange, price: 9, age: 8, miles: 95000, fuel: "diesel" },
  c7: { type: "suv", color: K.blue, price: 5, age: 13, miles: 160000, fuel: "diesel" },
};
const GROUPS = { A: ["a1", "a2", "a3", "a4"], B: ["b1", "b2", "b3", "b4"], C: ["c1", "c2", "c3", "c4", "c5", "c6", "c7"] };
const LEAF = Object.fromEntries(Object.entries(GROUPS).map(([k, ids]) => [k, mean(ids.map(i => CARS[i].price))]));
const RESID = Object.fromEntries(Object.entries(GROUPS).flatMap(([k, ids]) => ids.map(i => [i, CARS[i].price - LEAF[k]])));
const carTip = id => { const c = CARS[id]; return `**$${c.price}k** used-car price\nage ${c.age} years · ${c.miles.toLocaleString("en-US")} miles · ${c.fuel}`; };
const pc = (id, x, y, label, s = 1) => `<g transform="translate(${x},${y}) scale(${s})">` + car(0, 0, CARS[id].type, CARS[id].color) + tag(36, 2, label ?? `$${CARS[id].price}k`) + "</g>";
const avgLabel = (x, y, v, { size = 24 } = {}) => text(x, y, `Ø $${v.toFixed(2)}k =`, { size, fill: C.ml, anchor: "end" }) + hat(x + 8, y + 2, "y", { size: size * 1.15, fill: C.ml });

// =====================================================================================
// Decision tree (replaces decision_tree_1/2/3.png)
// =====================================================================================
function decisionTree() {
  resetSeed(41);
  const FIN = {}, ROW = (ids, x0, y, dx) => ids.forEach((id, i) => { FIN[id] = [x0 + i * dx, y]; });
  ROW(GROUPS.A, 40, 215, 98); ROW(GROUPS.B, 150, 405, 98); ROW(GROUPS.C, 610, 405, 98);
  const CLOUD = { a1: [430, 245], a2: [560, 300], a3: [520, 190], a4: [640, 205], b1: [770, 300], b2: [890, 330], b3: [700, 135],
    b4: [840, 210], c1: [580, 120], c2: [320, 330], c3: [790, 120], c4: [420, 370], c5: [640, 360], c6: [360, 200], c7: [940, 250] };
  const RIGHT = { b1: [905, 265], b2: [1060, 300], b3: [930, 175], b4: [1080, 185], c1: [800, 150], c2: [620, 270], c3: [960, 95],
    c4: [700, 300], c5: [800, 320], c6: [650, 175], c7: [1100, 105] };
  const cars = Object.keys(CARS).map((id, n) => {
    const [fx, fy] = FIN[id], [cx, cy] = CLOUD[id];
    const inner = g({ tip: carTip(id) }, pc(id, fx, fy, undefined, 1.3), hit(fx - 4, fy - 38, 116, 76));
    if (id[0] === "a")            // cloud -> left leaf in step 2
      return g({ step: 1, anim: "pop", style: `--delay:${0.2 + ((n * 7) % 15) * 0.045}s` },
        g({ step: 2, anim: "shift", style: `--from:translate(${cx - fx}px,${cy - fy}px);--delay:.5s` }, inner));
    const [rx, ry] = RIGHT[id];   // cloud -> right cloud (step 2) -> leaf (step 3)
    return g({ step: 1, anim: "pop", style: `--delay:${0.2 + ((n * 7) % 15) * 0.045}s` },
      g({ step: 3, anim: "shift", style: `--from:translate(${rx - fx}px,${ry - fy}px);--delay:.5s` },
        g({ step: 2, anim: "shift", style: `--from:translate(${cx - rx}px,${cy - ry}px);--delay:.5s` }, inner)));
  });
  const sum = ids => ids.map(i => CARS[i].price).join(" + ");
  const body = [
    g({ extra: 'data-until="1"' }, text(70, 175, "Training data", { size: 26, fill: C.ml }), arrow(200, 168, 300, 205, { color: C.ml, bend: -18, head: 13 })),
    g({ step: 2, anim: "fade", tip: "**First split:** the tree searches all features and thresholds and picks the split that makes the two subgroups as homogeneous as possible (lowest variance of the price)." },
      node(445, 62, "age < 4"), hit(400, 20, 90, 90)),
    g({ step: 2, anim: "draw", style: "--delay:.2s;--dur:.6s" }, branch(415, 95, 340, 182, "Yes", { side: -1 }), branch(475, 95, 535, 192, "No")),
    g({ step: 3, anim: "fade", tip: "**Second split** – only within the right subgroup (older cars). Splitting continues until a stopping rule is met, e.g. `max_depth` or `min_samples_leaf`." },
      node(555, 245, "mileage\n< 50,000", { size: 14 }), hit(510, 200, 90, 90)),
    g({ step: 3, anim: "draw", style: "--delay:.2s;--dur:.6s" }, branch(525, 280, 455, 368, "Yes", { side: -1 }), branch(590, 280, 665, 368, "No")),
    ...cars,
    g({ step: 4, anim: "pop", tip: `**Leaf prediction** = average price of the training cars in the leaf:\n(${sum(GROUPS.A)}) / 4 = ${LEAF.A.toFixed(2)}` }, avgLabel(255, 310, LEAF.A)),
    g({ step: 4, anim: "pop", style: "--delay:.25s", tip: `(${sum(GROUPS.B)}) / 4 = ${LEAF.B.toFixed(2)}` }, avgLabel(370, 500, LEAF.B)),
    g({ step: 4, anim: "pop", style: "--delay:.5s", tip: `(${sum(GROUPS.C)}) / 7 = ${LEAF.C.toFixed(2)}\nA new car that ends up in this leaf gets the prediction $${LEAF.C.toFixed(2)}k.` }, avgLabel(985, 500, LEAF.C)),
  ];
  figure({ name: "decision_tree", w: 1330, h: 530, outDir: OUT, title: "Decision tree",
    desc: "Training cars with prices are split by age < 4 and mileage < 50,000; each leaf predicts the average price.", body: body.join("\n") });
}

// =====================================================================================
// Random forest
// =====================================================================================
function randomForest() {
  resetSeed(51);
  const group = (ids, x0, y0, perRow = 3, dx = 84, dy = 70, step, delay = 0) => ids.map((id, i) =>
    g({ step, anim: "pop", style: `--delay:${delay + i * 0.06}s`, tip: `**$${CARS[id].price}k** – part of this tree's bootstrap sample` },
      pc(id, x0 + (i % perRow) * dx, y0 + Math.floor(i / perRow) * dy, undefined, 1.35), hit(x0 + (i % perRow) * dx - 3, y0 + Math.floor(i / perRow) * dy - 36, 116, 72)));
  const T = (step, title, x, parts) => [g({ step, anim: "fade" }, text(x, 40, title, { size: 30, fill: C.ml, anchor: "middle" })), ...parts];
  // tree 1 (bootstrap sample: a2,a3,a4 | b2,b3,b4 | c1,c2,c3,c4,c5)
  const t1 = T(1, "1. Tree", 275, [
    g({ step: 1, anim: "fade", style: "--delay:.2s" }, node(275, 130, "age < 4"), branch(245, 165, 185, 240, "Yes", { side: -1 }), branch(305, 165, 360, 248, "No"),
      node(372, 290, "mileage\n< 50,000", { size: 14 }), branch(345, 325, 290, 405, "Yes", { side: -1 }), branch(400, 325, 460, 405, "No")),
    ...group(["a2", "a3", "a4"], 15, 275, 3, 84, 70, 1, .5), ...group(["b2", "b3", "b4"], 130, 435, 3, 84, 70, 1, .7),
    ...group(["c1", "c2", "c3", "c4", "c5"], 400, 435, 3, 84, 70, 1, .9)]);
  const t2 = T(2, "2. Tree", 1010, [
    g({ step: 2, anim: "fade", style: "--delay:.2s" }, node(1010, 125, "fuel ==\n'diesel'", { size: 14 }), branch(978, 160, 920, 238, "Yes", { side: -1 }), branch(1042, 160, 1100, 238, "No"),
      node(848, 290, "age < 8"), branch(818, 325, 760, 400, "Yes", { side: -1 }), branch(878, 325, 935, 400, "No"),
      node(1160, 290, "manufac-\nturer ==\n'bmw'", { size: 13 }), branch(1130, 325, 1072, 400, "Yes", { side: -1 }), branch(1190, 325, 1250, 400, "No")),
    ...group(["a3", "a4"], 690, 435, 2, 84, 70, 2, .5), ...group(["c6", "c7"], 870, 435, 2, 84, 70, 2, .6),
    ...group(["c2", "c3", "c4", "c5"], 1045, 435, 2, 84, 70, 2, .7), ...group(["a1", "b3", "a2"], 1240, 435, 3, 84, 70, 2, .8)]);
  const tN = T(3, "N. Tree", 2010, [
    g({ step: 3, anim: "fade", style: "--delay:.2s" }, node(2010, 125, "mileage\n< 30,000", { size: 14 }), branch(1978, 160, 1920, 238, "Yes", { side: -1 }), branch(2042, 160, 2100, 238, "No"),
      node(1850, 290, "mileage\n< 20,000", { size: 14 }), branch(1820, 325, 1762, 400, "Yes", { side: -1 }), branch(1880, 325, 1937, 400, "No"),
      node(2165, 290, "color ==\n'red'", { size: 14 }), branch(2135, 325, 2077, 400, "Yes", { side: -1 }), branch(2195, 325, 2255, 400, "No")),
    ...group(["a3", "a4", "a2"], 1690, 435, 2, 84, 70, 3, .5), ...group(["b3", "a2"], 1870, 435, 2, 84, 70, 3, .6),
    ...group(["c2", "c3", "c1"], 2040, 435, 2, 84, 70, 3, .7), ...group(["c7", "b4", "b1", "b2"], 2240, 435, 2, 84, 70, 3, .8)]);
  // prediction for a new car: age 3, 25,000 miles, petrol, Toyota, white
  const P = [mean([23, 20, 37]), mean([21, 21, 23]), mean([21, 23])];
  const ring = (cx, cy, r = 46) => `<circle cx="${cx}" cy="${cy}" r="${r}" fill="none" stroke="${C.red}" stroke-width="4" stroke-dasharray="7 6"/>`;
  const box = (x, y, w, h) => `<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="14" fill="none" stroke="${C.red}" stroke-width="3.5" stroke-dasharray="7 6"/>`;
  const pred = [
    g({ step: 4, anim: "fade", tip: "**New car:** age 3 years · 25,000 miles · petrol · Toyota · white. Every tree routes it from the root to a leaf." },
      car(1330, 660, "sedan", K.white, 1.8), text(1430, 692, "new car: 3 years · 25,000 miles · petrol · Toyota · white", { size: 26 }), hit(1325, 645, 800, 64)),
    g({ step: 4, anim: "fade", style: "--delay:.4s" }, ring(275, 130), box(5, 240, 270, 90), ring(1010, 125), ring(1160, 290), box(1230, 400, 270, 90),
      ring(2010, 125), ring(1850, 290), box(1862, 400, 190, 90)),
    ...[[130, P[0], "₁"], [1350, P[1], "₂"], [1950, P[2], "N"]].map(([x, v, i], k) =>
      g({ step: 4, anim: "pop", style: `--delay:${0.8 + k * 0.2}s`, tip: "Each tree predicts the average price of its leaf." },
        text(x, 600, `ŷ${i === "N" ? "_{N}" : i} = $${v.toFixed(1)}k`, { font: "math", size: 30, fill: C.red, anchor: "middle" }))),
    g({ step: 4, anim: "pop", style: "--delay:1.6s", tip: "**Bagging:** averaging many de-correlated trees reduces the variance of the prediction (less overfitting than a single tree)." },
      text(1545, 770, "ŷ = (ŷ₁ + ŷ₂ + … + ŷ_{N}) / N", { font: "math", size: 36, fill: C.red, anchor: "middle" })),
  ];
  const body = [g({ step: 3, anim: "fade" }, text(1545, 245, "...", { size: 44, anchor: "middle" })), ...t1, ...t2, ...tN, ...pred];
  figure({ name: "random_forest", w: 2440, h: 800, outDir: OUT, title: "Random forest",
    desc: "Several decision trees, each trained on a bootstrap sample with different splits; the forest averages their predictions.", body: body.join("\n") });
}

// =====================================================================================
// Gradient boosting
// =====================================================================================
function gradientBoosting() {
  resetSeed(61);
  const rtag = (id, x, y, v, extra = {}) => tag(x + 36, y + 2, fmt(v), { w: 50, fill: v >= 0 ? "#d3f9d8" : "#ffe3e3", stroke: v >= 0 ? "#2f9e44" : C.red, ...extra });
  const residTip = (id, leaf) => `**$${CARS[id].price}k** actual price − $${LEAF[leaf].toFixed(2)}k prediction of tree 1\n= residual ${fmt(RESID[id])}k`;
  // ----- tree 1 -----
  const leaf1 = (ids, x0, y, leaf, d) => ids.map((id, i) => {
    const x = x0 + i * 72;
    return [g({ step: 1, anim: "pop", style: `--delay:${d + i * 0.05}s`, tip: carTip(id) }, pc(id, x, y), hit(x - 3, y - 28, 70, 58)),
      g({ step: 2, anim: "pop", style: `--delay:${0.2 + i * 0.08}s`, tip: residTip(id, leaf) }, text(x + 24, y + 62, fmt(RESID[id]), { font: "title", size: 19, fill: C.ml, anchor: "middle" }))];
  }).flat();
  const t1 = [
    g({ step: 1, anim: "fade" }, text(330, 30, "1. Tree", { size: 26, fill: C.ml, anchor: "middle" }),
      node(330, 100, "age < 4"), branch(300, 135, 230, 205, "Yes", { side: -1 }), branch(360, 135, 425, 205, "No"),
      node(440, 250, "mileage\n< 50,000", { size: 14 }), branch(410, 285, 345, 360, "Yes", { side: -1 }), branch(470, 285, 540, 360, "No")),
    g({ step: 1, anim: "fade", style: "--delay:.6s" }, avgLabel(185, 340, LEAF.A, { size: 22 }), avgLabel(290, 515, LEAF.B, { size: 22 }), avgLabel(790, 515, LEAF.C, { size: 22 })),
    ...leaf1(GROUPS.A, 10, 235, "A", .3), ...leaf1(GROUPS.B, 110, 410, "B", .4), ...leaf1(GROUPS.C, 500, 410, "C", .5),
    g({ step: 2, anim: "fade", tip: "**Residual** = actual − predicted. The residuals are what tree 1 got wrong." },
      text(560, 300, "residual = actual − predicted", { size: 22, fill: C.ml })),
  ];
  // ----- tree 2 on residuals -----
  const L2 = { LL: ["a3", "a4", "b1", "b2"], LR: ["c6", "c7"], RL: ["c2", "c3", "c4", "c5"], RR: ["a1", "b3", "a2", "c1", "b4"] };
  const Y2 = 650;
  const leaf2 = (ids, x0, y0, perRow, d) => ids.map((id, i) => {
    const x = x0 + (i % perRow) * 82, y = y0 + Math.floor(i / perRow) * 60;
    return g({ step: 3, anim: "pop", style: `--delay:${d + i * 0.06}s`, tip: `Residual of this car after tree 1: **${fmt(RESID[id])}k** – tree 2 learns to predict it.` },
      car(x, y, CARS[id].type, CARS[id].color) + rtag(id, x, y, RESID[id]), hit(x - 3, y - 28, 92, 56));
  });
  const m2 = Object.fromEntries(Object.entries(L2).map(([k, ids]) => [k, mean(ids.map(i => RESID[i]))]));
  const t2 = [
    g({ step: 3, anim: "fade" }, text(330, 570, "+", { size: 34, anchor: "middle" }), text(330, Y2 - 20, "2. Tree trained on residuals", { size: 26, fill: C.ml, anchor: "middle" }),
      node(330, Y2 + 50, "fuel ==\n'diesel'", { size: 14 }), branch(300, Y2 + 85, 225, Y2 + 160, "Yes", { side: -1 }), branch(360, Y2 + 85, 435, Y2 + 160, "No"),
      node(190, Y2 + 205, "age < 8"), branch(160, Y2 + 240, 95, Y2 + 315, "Yes", { side: -1 }), branch(220, Y2 + 240, 275, Y2 + 315, "No"),
      node(480, Y2 + 205, "manufac-\nturer ==\n'bmw'", { size: 13 }), branch(450, Y2 + 240, 400, Y2 + 315, "Yes", { side: -1 }), branch(510, Y2 + 240, 610, Y2 + 315, "No")),
    ...leaf2(L2.LL, 0, Y2 + 345, 2, .4), ...leaf2(L2.LR, 200, Y2 + 345, 1, .5), ...leaf2(L2.RL, 330, Y2 + 345, 2, .6), ...leaf2(L2.RR, 560, Y2 + 345, 3, .7),
    ...[["LL", 80], ["LR", 225], ["RL", 410], ["RR", 680]].map(([k, x], i) =>
      g({ step: 3, anim: "pop", style: `--delay:${1.2 + i * 0.15}s`, tip: `Tree 2 predicts the average residual of its leaf: **${fmt(m2[k])}k** – a correction to tree 1.` },
        text(x, Y2 + 495, `Ø ${fmt(m2[k])}`, { font: "title", size: 20, fill: C.ml, anchor: "middle" }))),
  ];
  // ----- tree N -----
  const YN = 1290;
  const leafN = (ids, x0, y0, perRow, d) => ids.map((id, i) => {
    const x = x0 + (i % perRow) * 60, y = y0 + Math.floor(i / perRow) * 40;
    return g({ step: 4, anim: "pop", style: `--delay:${d + i * 0.05}s` }, car(x, y, CARS[id].type, CARS[id].color));
  });
  const tN = [
    g({ step: 4, anim: "fade", tip: "Each further tree is trained on the residuals that are **still left** after all previous trees." },
      text(330, 1215, "+ ... +", { size: 30, anchor: "middle" }), text(330, YN - 20, "N. Tree trained on residuals", { size: 26, fill: C.ml, anchor: "middle" }), hit(150, 1185, 360, 120),
      node(330, YN + 50, "mileage\n< 30,000", { size: 14 }), branch(300, YN + 85, 225, YN + 160, "Yes", { side: -1 }), branch(360, YN + 85, 435, YN + 160, "No"),
      node(190, YN + 205, "mileage\n< 20,000", { size: 14 }), branch(160, YN + 240, 95, YN + 315, "Yes", { side: -1 }), branch(220, YN + 240, 275, YN + 315, "No"),
      node(480, YN + 205, "color ==\n'red'", { size: 14 }), branch(450, YN + 240, 400, YN + 315, "Yes", { side: -1 }), branch(510, YN + 240, 600, YN + 315, "No")),
    ...leafN(["a3", "a4", "a2"], 20, YN + 340, 2, .4), ...leafN(["b3", "a1"], 210, YN + 340, 2, .5),
    ...leafN(["c2", "c3", "c1"], 350, YN + 340, 2, .6), ...leafN(["c7", "b4", "b1", "b2"], 550, YN + 340, 2, .7),
  ];
  const formula = g({ step: 5, anim: "pop", tip: "**Final prediction** = prediction of tree 1 plus the (shrunken) corrections of all later trees. η is the `learning_rate`." },
    text(500, YN + 470, "ŷ = ŷ₁ + η·ŷ₂ + … + η·ŷ_{N}", { font: "math", size: 34, fill: C.red, anchor: "middle" }));
  figure({ name: "gradient_boosting", w: 1010, h: YN + 490, outDir: OUT, title: "Gradient boosting",
    desc: "Tree 1 predicts prices; its residuals are the targets of tree 2, and so on. The final prediction adds up all trees.",
    body: [...t1, ...t2, ...tN, formula].join("\n") });
}

// =====================================================================================
// Bias-variance trade-off
// =====================================================================================
function biasVariance() {
  resetSeed(71);
  const O = [72, 572], W = 640, H = 520;
  const X = t => O[0] + 60 + t * (W - 60), Y = v => O[1] - v * H;
  const bias = t => 0.03 + 0.8 * Math.exp(-4.6 * t), vari = t => 0.06 + 0.06 * t + 0.62 * Math.pow(t, 5.2), tot = t => bias(t) + vari(t) + 0.04;
  const ts = Array.from({ length: 60 }, (_, i) => i / 59);
  let tOpt = 0; ts.forEach(t => { if (tot(t) < tot(tOpt)) tOpt = t; });
  for (let t = tOpt - 0.02; t <= tOpt + 0.02; t += 0.001) if (tot(t) < tot(tOpt)) tOpt = t;
  const pts = f => ts.map(t => [X(t), Y(f(t))]);
  const body = [
    g({ step: 1, anim: "draw", style: "--dur:.8s" }, arrow(O[0], O[1], O[0], 30, { head: 14, width: 3 }), arrow(O[0], O[1], 715, O[1], { head: 14, width: 3 })),
    g({ step: 1, anim: "fade", style: "--delay:.5s" }, text(30, 85, "Error", { size: 24, extra: 'transform="rotate(-90 30 85)"' }), text(715, 645, "Model Complexity", { size: 24, anchor: "end" })),
    g({ tip: "**Underfitting:** too simple a model (e.g. a very shallow tree) misses real patterns – high bias." }, hit(130, 60, 230, 500)),
    g({ tip: "**Overfitting:** too complex a model (e.g. a very deep tree) also fits the noise of the training data – high variance." }, hit(560, 60, 160, 500)),
    g({ step: 2, anim: "draw", style: "--dur:1.4s", tip: "**Bias²:** systematic error from overly simple assumptions. Falls with model complexity." },
      curve(pts(bias), { stroke: C.red, strokeWidth: 3, roughness: 0.4 }), arrow(X(0.97), Y(bias(0.97)), X(1.03), Y(bias(1.03)), { color: C.red, head: 14 })),
    g({ step: 2, anim: "fade", style: "--delay:1s" }, text(712, 470, "Bias", { size: 26, fill: C.red }), text(762, 455, "2", { size: 16, fill: C.red })),
    g({ step: 3, anim: "draw", style: "--dur:1.4s", tip: "**Variance:** sensitivity to the particular training sample. Rises with model complexity." },
      curve(pts(vari), { stroke: C.ml, strokeWidth: 3, roughness: 0.4 })),
    g({ step: 3, anim: "fade", style: "--delay:1s" }, text(722, 140, "Variance", { size: 26, fill: C.ml })),
    g({ step: 4, anim: "draw", style: "--dur:1.6s", tip: "**Total error** (on new data) = bias² + variance + irreducible noise." },
      curve(pts(tot), { stroke: C.ink, strokeWidth: 3.2, roughness: 0.4 })),
    g({ step: 4, anim: "fade", style: "--delay:1.2s" }, text(530, 75, "Total Error", { size: 26 })),
    g({ step: 5, anim: "growy", style: `--origin:${X(tOpt)}px ${O[1]}px;--dur:.8s`, tip: "**Optimum:** the complexity with the lowest total error – found in practice by cross-validation (e.g. tuning `max_depth`)." },
      `<path d="M${X(tOpt)},${O[1]} V${Y(tot(tOpt)) - 4}" stroke="${C.ink}" stroke-width="2.2" stroke-dasharray="4 6"/>`, hit(X(tOpt) - 12, Y(tot(tOpt)), 24, O[1] - Y(tot(tOpt)))),
    g({ step: 5, anim: "pop", style: "--delay:.6s" }, text(X(tOpt), O[1] + 34, "Optimum", { size: 16, anchor: "middle" }),
      `<circle cx="${X(tOpt)}" cy="${Y(tot(tOpt))}" r="7" fill="${C.ink}"/>`),
    g({ step: 5, anim: "fade", style: "--delay:.9s" }, text(220, 605, "← underfitting", { size: 18, fill: C.grey, anchor: "middle" }), text(X(tOpt) + 150, 605, "overfitting →", { size: 18, fill: C.grey, anchor: "middle" })),
  ];
  figure({ name: "biasvariance", w: 860, h: 660, outDir: OUT, title: "Bias-variance trade-off",
    desc: "Bias squared falls and variance rises with model complexity; the total error is minimal at the optimum.", body: body.join("\n") });
}

// =====================================================================================
// Cross-validation
// =====================================================================================
function crossValidation() {
  resetSeed(81);
  const ords = ["1st", "2nd", "3rd", "4th", "5th"], X0 = 185, DX = 72, Y0 = 178, DY = 95;
  const rows = ords.map((o, r) => {
    const y = Y0 + r * DY;
    const cells = [0, 1, 2, 3, 4].map(c => rpath(`M${X0 + c * DX + 12},${y} H${X0 + c * DX + 58} Q${X0 + c * DX + 68},${y} ${X0 + c * DX + 68},${y + 10} V${y + 56} Q${X0 + c * DX + 68},${y + 66} ${X0 + c * DX + 58},${y + 66} H${X0 + c * DX + 12} Q${X0 + c * DX + 2},${y + 66} ${X0 + c * DX + 2},${y + 56} V${y + 10} Q${X0 + c * DX + 2},${y} ${X0 + c * DX + 12},${y} Z`,
      { fill: c === r ? C.ml : "#fff", fillStyle: "solid", roughness: 0.7, strokeWidth: 2 }));
    return g({ step: r + 1, anim: "fade", tip: `**Iteration ${r + 1}:** train the model on the 4 white folds, evaluate it on fold ${r + 1} (teal) → score s(e)${"₁₂₃₄₅"[r]}.` },
      text(150, y + 42, o, { size: 22, anchor: "middle" }), ...cells,
      g({ step: r + 1, anim: "draw", style: "--delay:.4s;--dur:.5s" }, arrow(578, y + 33, 655, y + 33, { head: 13, width: 4.5 })),
      g({ step: r + 1, anim: "pop", style: "--delay:.8s" }, text(690, y + 45, `s(e)_{${r + 1}}`, { size: 32 })));
  });
  const body = [
    g({ step: 1, anim: "fade", tip: "The data is split into **k = 5 folds** of equal size." },
      text(135, 47, "Validation\nfold", { size: 28, anchor: "middle", lh: 1.25 }), text(388, 42, "Training\nfold", { size: 28, anchor: "middle", lh: 1.25 }),
      arrow(198, 122, 220, 172, { head: 11 }), rpath("M278,132 H508", { strokeWidth: 2 }), arrow(278, 132, 262, 172, { head: 11 }), arrow(508, 132, 524, 172, { head: 11 })),
    g({ step: 1, anim: "fade", style: "--delay:.3s" }, text(42, 420, "k Iterations (k-Folds)", { size: 24, anchor: "middle", extra: 'transform="rotate(-90 42 420)"' })),
    ...rows,
    g({ step: 6, anim: "draw", style: "--dur:.8s" }, rpath("M835,205 H878 V635 H835", { strokeWidth: 1.8 })),
    g({ step: 6, anim: "pop", style: "--delay:.6s", tip: "**Cross-validated performance** = average of the k validation scores – a more reliable estimate of how the model performs on unseen data than a single split." },
      text(915, 395, "Performance", { size: 30 }), text(920, 445, "= 1/5 · ∑_{i} s(e)_{i}", { size: 26 }), hit(905, 360, 220, 110)),
  ];
  figure({ name: "cross_validation", w: 1140, h: 660, outDir: OUT, title: "Cross-validation",
    desc: "5-fold cross-validation: in each of five iterations another fold is used for validation; the performance is the average score.", body: body.join("\n") });
}

// =====================================================================================
// Grid search vs. random search
// =====================================================================================
function search() {
  resetSeed(91);
  const panel = (x, y, w, h, title, tip, step) => [
    g({ step, anim: "fade", tip }, rpath(`M${x},${y} H${x + w} V${y + h} H${x} Z`, { strokeWidth: 2.6, roughness: 0.9 }), hit(x, y, w, h)),
    g({ step, anim: "fade" }, text(x + w / 2, y - 70, title, { size: 34, anchor: "middle" }),
      text(x + w / 2, y + h + 75, "Hyperparameter 1", { size: 24, anchor: "middle" }),
      text(x - 70, y + h / 2, "Hyperparameter 2", { size: 24, anchor: "middle", extra: `transform="rotate(-90 ${x - 70} ${y + h / 2})"` }))];
  const dash = (x1, y1, x2, y2) => `<path d="M${x1},${y1} L${x2},${y2}" stroke="${C.ink}" stroke-width="1.6" stroke-dasharray="7 7"/>`;
  const contour = (cx, cy) => [100, 72, 46, 22].map((r, i) => `<ellipse cx="${cx}" cy="${cy}" rx="${r * 1.25}" ry="${r}" fill="${C.ai}" opacity="${0.1 + i * 0.07}"/>`).join("");
  const dot = (x, y, step, d, tip) => g({ step, anim: "pop", style: `--delay:${d}s`, tip }, `<circle cx="${x}" cy="${y}" r="12" fill="${C.ml}"/>`, hit(x - 14, y - 14, 28, 28));
  const gx = [160, 335, 520], gy = [178, 340, 482];
  const rnd = [[950, 263], [982, 271], [1140, 234], [1106, 300], [1273, 319], [1186, 383], [981, 443], [1105, 430], [1288, 493]];
  const OPT = [[450, 227], [1185, 235]];
  const optTip = "**Optimum** (unknown in practice): the hyperparameter combination with the best cross-validated performance.";
  const pointTip = "One model per combination, trained and cross-validated.";
  const diamond = (x, y) => `<path d="M${x},${y - 14} L${x + 14},${y} L${x},${y + 14} L${x - 14},${y} Z" fill="${C.red}"/>`;
  const ring = (x, y) => `<circle cx="${x}" cy="${y}" r="24" fill="none" stroke="${C.red}" stroke-width="3" stroke-dasharray="6 5"/>`;
  const body = [
    `<defs><clipPath id="clipGrid"><rect x="100" y="112" width="480" height="443"/></clipPath><clipPath id="clipRnd"><rect x="835" y="120" width="477" height="442"/></clipPath></defs>`,
    g({ tip: "Hidden performance landscape: the darker, the better the model. Search strategies only see the points they evaluate." }, `<g clip-path="url(#clipGrid)">${contour(...OPT[0])}</g>`, `<g clip-path="url(#clipRnd)">${contour(...OPT[1])}</g>`),
    ...panel(100, 112, 480, 443, "Grid Search", "**Grid search:** evaluates every combination of a fixed set of values – exhaustive, but the number of fits grows exponentially with the number of hyperparameters.", 1),
    ...panel(835, 120, 477, 442, "Random Search", "**Random search:** evaluates randomly sampled combinations – with the same budget it tries many more distinct values per hyperparameter.", 1),
    g({ step: 1, anim: "fade" }, ...gx.map(x => dash(x, 112, x, 555)), ...gy.map(y => dash(100, y, 580, y)),
      dash(895, 120, 897, 560), dash(1070, 120, 1072, 562), dash(1255, 120, 1257, 562), dash(835, 182, 1312, 184), dash(835, 343, 1312, 350), dash(835, 487, 1312, 490)),
    ...gy.flatMap((y, r) => gx.map((x, c) => dot(x, y, 2, 0.2 + (r * 3 + c) * 0.18, pointTip))),
    ...rnd.map(([x, y], i) => dot(x, y, 3, 0.2 + i * 0.18, pointTip)),
    ...OPT.map(([x, y]) => g({ step: 4, anim: "pop", tip: optTip }, diamond(x, y), text(x, y + 40, "Optimum", { size: 16, anchor: "middle" }), hit(x - 16, y - 16, 32, 32))),
    g({ step: 4, anim: "pop", style: "--delay:.5s", tip: "Best grid point: the grid never tests values between its fixed lines." }, ring(520, 178), text(520, 145, "best found", { size: 16, fill: C.red, anchor: "middle" })),
    g({ step: 4, anim: "pop", style: "--delay:.7s", tip: "Best random point: closer to the optimum with the same number of fits (9)." }, ring(1140, 234), text(1110, 205, "best found", { size: 16, fill: C.red, anchor: "middle" })),
  ];
  figure({ name: "search", w: 1340, h: 660, outDir: OUT, title: "Grid search vs. random search",
    desc: "Nine fits each: grid search evaluates a 3×3 grid, random search nine random combinations, which land closer to the optimum.", body: body.join("\n") });
}

decisionTree();
randomForest();
gradientBoosting();
biasVariance();
crossValidation();
search();

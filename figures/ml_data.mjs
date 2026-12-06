// Interactive figures for module 1 (ML): data & feature engineering figures.  Run:  node figures/ml_data.mjs
// rv · ml_pipelines · vin · lease_contract · one_hot_encoding
import path from "node:path";
import { fileURLToPath } from "node:url";
import { C, arrow, box, figure, g, hit, line, linearPath, resetSeed, rpath, text } from "./lib.mjs";
import { CAR_COLORS, car } from "./icons.mjs";

const OUT = path.join(path.dirname(fileURLToPath(import.meta.url)), "..", "1_ml", "img");
const BLUE = "#1971c2";        // "hand-filled" form values
const SOFTRED = "#ff8787";

// =====================================================================================
// rv: slowest vs. fastest depreciating cars (data: Diminished Value of Georgia)
// =====================================================================================
function rv() {
  resetSeed(301);
  // [model, 5-year depreciation in %, average difference from MSRP in $k, icon type]
  const SLOW = [["Porsche 911 (Coupe)", 9, 18.1, "sedan"], ["Porsche 718 Cayman", 18, 13.3, "sedan"], ["Toyota Tacoma", 20, 8.3, "pickup"],
    ["Jeep Wrangler", 21, 8.9, "suv"], ["Honda Civic", 22, 5.8, "sedan"], ["Subaru BRZ", 23, 8.1, "sedan"], ["Chevrolet Camaro", 24, 10.1, "sedan"],
    ["Toyota C-HR", 24, 6.6, "suv"], ["Subaru Crosstrek", 25, 7.2, "suv"], ["Toyota Corolla", 25, 5.8, "sedan"]];
  const FAST = [["Maserati Quattroporte", 65, 90.6, "sedan"], ["BMW 7 Series", 62, 72.4, "sedan"], ["Maserati Ghibli", 61, 58.6, "sedan"],
    ["BMW 5 Series (Hybrid)", 59, 37.9, "sedan"], ["Cadillac Escalade ESV", 59, 63.8, "suv"], ["BMW X5", 58, 44.8, "suv"],
    ["INFINITI QX80", 58, 47.3, "suv"], ["Maserati Levante", 58, 55.8, "suv"], ["Jaguar XF", 58, 39.7, "sedan"], ["Audi A7", 57, 48.9, "sedan"]];
  const K = 4.9, Y0 = 125, DY = 52;
  const avg = (rows, j) => rows.reduce((s, r) => s + r[j], 0) / rows.length;

  const panel = (rows, px, title, fill, stepBars, stepAvg, colors) => {
    const bx = px + 330;
    const a = avg(rows, 1), m = avg(rows, 2);
    const out = [
      g({ step: stepBars, anim: "fade" }, text(px + 330, 55, title, { font: "title", size: 25, anchor: "middle" }),
        text(bx + 160, Y0 + 10 * DY + 28, "5-year depreciation", { size: 18, fill: C.grey, anchor: "middle" }),
        line(bx, Y0 + 10 * DY - 34, bx + 340, Y0 + 10 * DY - 34, { strokeWidth: 1.4, stroke: C.grey, roughness: 0.4 }),
        ...[0, 20, 40, 60].map(v => text(bx + v * K, Y0 + 10 * DY - 12, `${v}%`, { size: 15, fill: C.grey, anchor: "middle" }))),
    ];
    rows.forEach(([name, dep, diff, type], i) => {
      const y = Y0 + i * DY;
      const tip = `**${name}**\nloses **${dep}%** of its value within 5 years\n≈ $${diff.toFixed(1)}k below its original MSRP`;
      out.push(g({ step: stepBars, anim: "fade", tip, style: `--delay:${0.1 + i * 0.08}s` },
        car(px + 8, y - 16, type, colors[i % colors.length], 0.9),
        text(px + 60, y + 6, `${i + 1}. ${name}`, { size: 18 }),
        g({ step: stepBars, anim: "growx", style: `--origin:${bx}px ${y}px;--delay:${0.2 + i * 0.08}s` }, box(bx, y - 15, dep * K, 30, 6, fill, { strokeWidth: 1.6 })),
        text(bx + dep * K + 8, y + 7, `${dep}%`, { font: "title", size: 16 }),
        hit(px, y - 24, 690, 48)));
    });
    const ax = bx + a * K;
    out.push(g({ step: stepAvg, anim: "fade", tip: `Average over the 10 models: **${a.toFixed(1)}%** depreciation after 5 years, ≈ **$${m.toFixed(1)}k** below MSRP.` },
      g({ step: stepAvg, anim: "growy", style: `--origin:${ax}px ${Y0 - 30}px` },
        `<path d="M${ax},${Y0 - 30} L${ax},${Y0 + 10 * DY - 34}" stroke="${C.ink}" stroke-width="2.2" stroke-dasharray="8 6"/>`),
      text(ax, Y0 - 38, `ø ${a.toFixed(1)}%  ·  $${m.toFixed(1)}k`, { size: 20, anchor: a > 40 ? "end" : "start", fill: C.ink }),
      hit(ax - 10, Y0 - 60, 20, 10 * DY + 30)));
    return out;
  };
  const W = CAR_COLORS.white, G = CAR_COLORS.grey;
  const body = [
    ...panel(SLOW, 20, "Top 10 slowest depreciating cars (US)", C.ml, 1, 2, [G, G, "#495057", W, W, W, "#495057", G, G, W]),
    ...panel(FAST, 740, "Top 10 fastest depreciating cars (US)", SOFTRED, 3, 4, [W, "#a5806a", W, W, G, W, G, G, G, G]),
    g({ step: 4, anim: "pop", style: "--delay:.6s", tip: "Brand and segment matter: affordable, reliable models and sports cars hold their value; luxury sedans and large luxury SUVs lose most of it." },
      text(720, 735, "Luxury cars lose ≈ 3× as much of their value – the brand and model drive the residual value", { size: 22, fill: C.red, anchor: "middle" })),
  ];
  figure({ name: "rv", w: 1440, h: 770, outDir: OUT, title: "Slowest vs. fastest depreciating cars in the US",
    desc: "Five-year depreciation of the ten slowest (average 21.1%) and ten fastest (average 59.5%) depreciating car models in the US.", body: body.join("\n") });
}

// =====================================================================================
// ml_pipelines: training vs. inference pipeline
// =====================================================================================
function mlPipelines() {
  resetSeed(311);
  const BW = 245, BH = 105;
  const node = (x, y, label, fill, step, delay, tip) => g({ step, anim: "pop", tip, style: `--delay:${delay}s` },
    box(x, y, BW, BH, 6, fill, { strokeWidth: 1.6, stroke: fill === C.ml ? "#0c8599" : "#03443a" }),
    text(x + BW / 2, y + BH / 2 + (label.includes("\n") ? -6 : 10), label, { size: 30, fill: "#fff", anchor: "middle", lh: 1.15 }));
  const lab = (x, y, s) => text(x, y, s, { font: "title", size: 19, anchor: "middle" });
  const vEdge = (x, y1, y2, label, step, delay, tip) => {
    const ym = (y1 + y2) / 2;
    return g({ step, anim: "fade", tip, style: `--delay:${delay}s` }, line(x, y1 + 6, x, ym - 22, { strokeWidth: 2 }), lab(x, ym + 7, label),
      arrow(x, ym + 18, x, y2 - 6, { head: 12, width: 2 }), hit(x - 80, ym - 20, 160, 40));
  };
  const hEdge = (x1, x2, y, label, step, delay, tip) => {
    const xm = (x1 + x2) / 2, hw = label.length * 6.3 + 10;
    return g({ step, anim: "fade", tip, style: `--delay:${delay}s` }, line(x1 + 6, y, xm - hw, y, { strokeWidth: 2 }), lab(xm, y + 7, label),
      arrow(xm + hw, y, x2 - 6, y, { head: 12, width: 2 }), hit(xm - hw, y - 20, 2 * hw, 40));
  };
  const T = C.ml, I = C.dl;
  const sameSteps = "Exactly the same transformation as in the training pipeline – fitted on the training data only, never re-fitted on new data.";
  const body = [
    // legend
    `<rect x="585" y="92" width="20" height="20" rx="4" fill="${T}"/>`, lab(710, 109, "TRAINING PIPELINE"),
    `<rect x="855" y="92" width="20" height="20" rx="4" fill="${I}"/>`, lab(987, 109, "INFERENCE PIPELINE"),
    // step 1: preprocessing & encoding
    node(40, 20, "Data in\noriginal state", T, 1, 0, "**Raw data**: used-car listings as collected – missing values, outliers, implausible entries."),
    vEdge(162, 125, 265, "PREPROCESSING", 1, 0.25, "**Preprocessing**: remove implausible prices and mileages, impute missing values (e.g. manufacturer from the VIN)."),
    node(40, 265, "Cleaned data", T, 1, 0.45, "**Cleaned data**: plausible, complete records."),
    vEdge(162, 370, 508, "ENCODING", 1, 0.7, "**Encoding & feature selection**: turn categories into numbers (e.g. one-hot encoding) and keep only features known at lease start."),
    node(40, 508, "Selected data", T, 1, 0.9, "**Selected data**: the numeric feature matrix X and the target y (price)."),
    // step 2: split
    vEdge(162, 613, 750, "SPLITTING", 2, 0, "**Train-test split**: randomly partition the rows, e.g. 80 % training / 20 % validation."),
    hEdge(285, 495, 562, "SPLITTING", 2, 0, "**Train-test split**: randomly partition the rows, e.g. 80 % training / 20 % validation."),
    node(40, 750, "Training set", T, 2, 0.3, "**Training set**: the model learns its parameters from these rows only."),
    node(495, 508, "Validation set", T, 2, 0.3, "**Validation set**: held back to measure how well the model generalizes to unseen data."),
    // step 3: train, validate, fine-tune
    hEdge(285, 952, 802, "TRAINING", 3, 0, "**Training**: fit the model on the training set (`model.fit(X_train, y_train)`)."),
    node(952, 745, "ML model", T, 3, 0.3, "**ML model**: the fitted model, e.g. a decision tree, random forest or gradient boosting."),
    hEdge(740, 952, 560, "VALIDATION", 3, 0.6, "**Validation**: predict the validation set and compare with the actual prices."),
    node(952, 505, "Evaluation", T, 3, 0.8, "**Evaluation**: performance metrics such as RMSE or R² on the validation set."),
    vEdge(1074, 610, 745, "FINE TUNING", 3, 1.1, "**Fine tuning**: adjust hyperparameters (e.g. tree depth) and re-train until the validation performance is best."),
    // step 4: inference
    node(1423, 10, "New, never\nseen data", I, 4, 0, "**New data**: new lease contracts – cars whose residual value is still unknown."),
    vEdge(1545, 115, 255, "PREPROCESSING", 4, 0.2, sameSteps),
    node(1423, 255, "Cleaned data", I, 4, 0.4, sameSteps),
    vEdge(1545, 360, 498, "ENCODING", 4, 0.6, sameSteps),
    node(1423, 498, "Selected data", I, 4, 0.8, "**Selected data**: same features, same encoding as during training."),
    g({ step: 4, anim: "fade", style: "--delay:1s", tip: "**Inference**: the trained model is applied to the new data (`model.predict(X_new)`)." },
      line(1545, 609, 1545, 645, { strokeWidth: 2 }), lab(1545, 670, "INFERENCE"),
      linearPath([[1545, 684], [1545, 700], [1180, 700]], { strokeWidth: 2 }), arrow(1180, 700, 1180, 739, { head: 12, width: 2 }), hit(1180, 640, 420, 70)),
    hEdge(1197, 1423, 797, "PREDICTION", 4, 1.2, "**Prediction**: the model outputs a residual value forecast for every new car."),
    node(1423, 740, "Modeled data", I, 4, 1.4, "**Modeled data**: new contracts enriched with predicted residual values."),
  ];
  figure({ name: "ml_pipelines", w: 1690, h: 870, outDir: OUT, title: "Training and inference pipeline",
    desc: "Training pipeline (preprocessing, encoding, splitting, training, validation, fine tuning) and inference pipeline applying the same steps to new data.", body: body.join("\n") });
}

// =====================================================================================
// vin: anatomy of a Vehicle Identification Number
// =====================================================================================
function vin() {
  resetSeed(321);
  const VIN = "1G1YY26U0651XXXXX";
  const X = i => 80 + i * 37, BASE = 240;
  const SEG = [ // [from, to, color, tip]
    [0, 2, C.dl, "**Characters 1–3 – World Manufacturer Identifier (WMI):** country + manufacturer (+ division).\n**1G1** = Chevrolet passenger car, General Motors, USA."],
    [3, 7, C.ml, "**Characters 4–8 – vehicle descriptor:** model line, body style, restraint system and engine (manufacturer-specific)."],
    [8, 8, C.grey, "**Character 9 – check digit:** computed from the other 16 characters to detect typos."],
    [9, 9, BLUE, "**Character 10 – model year:** 6 = 2006 (codes repeat every 30 years)."],
    [10, 10, "#7048e8", "**Character 11 – assembly plant** (manufacturer-specific code)."],
    [11, 16, "#495057", "**Characters 12–17 – serial number:** sequential production number, unique per vehicle."],
  ];
  const label = (x, y, w, h, s, fill, tip, step, delay, extraBox = "") => g({ step, anim: "pop", tip, style: `--delay:${delay}s` },
    box(x, y, w, h, 8, fill, { stroke: "#fff", strokeWidth: 0.1, roughness: 0 }), extraBox,
    text(x + w / 2, y + h / 2 + (s.includes("\n") ? -3 : 7), s, { font: "title", size: 17, fill: "#fff", anchor: "middle", lh: 1.1 }));
  const conn = (pts, step, delay) => g({ step, anim: "draw", style: `--delay:${delay}s;--dur:.5s` }, linearPath(pts, { stroke: C.ink, strokeWidth: 1.8, roughness: 0.5 }));

  // hand-drawn car (front view)
  const B = "#4c6ef5", D = "#343a40", o = (f, extra = {}) => ({ stroke: C.ink, strokeWidth: 2.2, fill: f, fillStyle: "solid", roughness: 0.7, ...extra });
  const carFront = g({ step: 1, anim: "fade", tip: "The VIN is stamped on a plate at the bottom of the windshield (driver's side) and listed in the vehicle documents." },
    rpath("M562,645 h52 v40 q0,8 -8,8 h-36 q-8,0 -8,-8 Z", o(D)), rpath("M846,645 h52 v40 q0,8 -8,8 h-36 q-8,0 -8,-8 Z", o(D)),
    rpath("M600,512 L628,432 Q634,418 650,418 L810,418 Q826,418 832,432 L860,512 Z", o(B)),
    rpath("M614,508 L638,440 Q641,432 652,432 L808,432 Q819,432 822,440 L846,508 Z", o("#d0ebff")),
    rpath("M548,530 Q552,505 600,505 L860,505 Q908,505 912,530 L922,620 Q922,650 895,650 L565,650 Q538,650 538,620 Z", o(B)),
    rpath("M532,505 q-14,-14 4,-20 l30,4 l-4,18 Z", o(B)), rpath("M928,505 q14,-14 -4,-20 l-30,4 l4,18 Z", o(B)),
    rpath("M560,540 Q600,532 640,552 L632,572 Q590,575 562,560 Z", o("#f8f9fa")), rpath("M900,540 Q860,532 820,552 L828,572 Q870,575 898,560 Z", o("#f8f9fa")),
    rpath("M665,560 Q730,548 795,560 L790,598 Q730,606 670,598 Z", o("#495057")),
    rpath("M612,612 L848,612 L840,632 L620,632 Z", o("#495057")),
    `<rect x="772" y="497" width="52" height="11" rx="2" fill="#fff" stroke="${C.ink}" stroke-width="1.5"/>`, hit(530, 410, 400, 290));

  const chars = [...VIN].map((ch, i) => {
    const seg = SEG.find(s => i >= s[0] && i <= s[1]);
    return g({ step: 1, anim: "pop", style: `--delay:${0.3 + i * 0.05}s` },
      text(X(i), BASE, ch, { font: "title", size: 62, fill: seg[2], anchor: "middle" }));
  });
  const segHits = SEG.map(([a, b, , tip]) => g({ tip }, hit(X(a) - 18, BASE - 52, X(b) - X(a) + 36, 62)));
  const bracket = (a, b, y, up) => `M${X(a) - 14},${y} L${X(b) + 14},${y}`;

  const body = [
    carFront,
    g({ step: 1, anim: "draw", style: "--delay:1.2s;--dur:.7s" }, line(X(16) + 8, BASE + 12, 798, 498, { stroke: C.grey, strokeWidth: 3, roughness: 0.4 })),
    ...chars, ...segHits,
    // top labels
    label(35, 80, 150, 52, "Country of\nmanufacture", "#1c7ed6", "**1st character – country:** 1, 4, 5 = USA · 2 = Canada · 3 = Mexico · J = Japan · K = Korea · W = Germany.", 2, 0),
    conn([[110, 132], [110, 158], [X(0), 158], [X(0), 180]], 2, 0.2),
    label(215, 80, 215, 52, "Vehicle attributes\n(model, body, engine)", C.ml, SEG[1][3], 2, 0.15),
    conn([[322, 132], [322, 170]], 2, 0.3), g({ step: 2, anim: "draw", style: "--delay:.35s;--dur:.4s" }, rpath(bracket(3, 7, 172), { strokeWidth: 1.8, roughness: 0.5 })),
    label(470, 80, 230, 52, "Individual\nproduction number", "#495057", SEG[5][3], 2, 0.3),
    conn([[585, 132], [585, 170]], 2, 0.45), g({ step: 2, anim: "draw", style: "--delay:.5s;--dur:.4s" }, rpath(bracket(11, 16, 172), { strokeWidth: 1.8, roughness: 0.5 })),
    // bottom labels
    g({ step: 3, anim: "draw", style: "--dur:.4s" }, rpath(bracket(0, 2, 262), { strokeWidth: 1.8, roughness: 0.5 })),
    conn([[X(1), 262], [X(1), 300]], 3, 0.1),
    label(25, 300, 190, 56, "World Manufacturer\nIdentifier (WMI)", C.dl, SEG[0][3], 3, 0.1),
    conn([[X(8), 252], [X(8), 275], [285, 275], [285, 300]], 3, 0.25),
    label(235, 300, 100, 56, "Check\ndigit", C.grey, SEG[2][3], 3, 0.3),
    conn([[X(9), 252], [X(9), 300]], 3, 0.4),
    label(355, 300, 130, 56, "Model year", BLUE, SEG[3][3], 3, 0.45),
    conn([[X(10), 252], [X(10), 278], [575, 278], [575, 300]], 3, 0.55),
    label(505, 300, 140, 56, "Place of\nmanufacture", "#7048e8", SEG[4][3], 3, 0.6),
    // step 4: the WMI is what the notebook uses
    g({ step: 4, anim: "draw", style: "--dur:.8s" }, rpath(`M${X(0) - 26},${BASE - 56} H${X(2) + 26} V${BASE + 14} H${X(0) - 26} Z`, { stroke: C.red, strokeWidth: 3, roughness: 1.2 }),
      rpath("M21,296 H219 V360 H21 Z", { stroke: C.red, strokeWidth: 3, roughness: 1.2 })),
    g({ step: 4, anim: "fade", style: "--delay:.6s", tip: "The notebook maps the first three VIN characters to the manufacturer and fills in missing `manufacturer` values." },
      text(30, 400, "1G1 → Chevrolet (General Motors)", { size: 24, fill: C.red }),
      text(30, 432, "→ impute missing manufacturers from the VIN", { size: 20, fill: C.red }), hit(25, 375, 430, 70)),
  ];
  figure({ name: "vin", w: 960, h: 720, outDir: OUT, title: "Anatomy of a Vehicle Identification Number (VIN)",
    desc: "The 17-character VIN 1G1YY26U0651XXXXX: world manufacturer identifier, vehicle attributes, check digit, model year, plant and serial number.", body: body.join("\n") });
}

// =====================================================================================
// lease_contract: disclosure form, the three numbers that matter for the residual value
// =====================================================================================
function leaseContract() {
  resetSeed(331);
  const ROWS = [ // [operator, label, value, tip]
    ["", "Gross capitalized cost", "22,300.00", "Agreed value of the vehicle ($21,500) plus items paid over the lease term (service contracts, insurance, …)."],
    ["−", "Capitalized cost reduction", "3,500.00", "Down payment, trade-in allowance or rebates that reduce the capitalized cost."],
    ["=", "Adjusted capitalized cost", "18,800.00", "22,300 − 3,500 = **18,800** – the basis of the monthly payment."],
    ["−", "Residual value", "12,350.00", "**Residual value**: the lessor's estimate of the vehicle's value at the end of the lease, fixed at signing. If the car sells for less, the lessor makes a loss (**residual value risk**)."],
    ["=", "Depreciation and amortized amounts", "6,450.00", "18,800 − 12,350 = **6,450**: the loss in value the lessee pays for over the lease term."],
    ["+", "Rent charge", "5,295.00", "The lessor's financing charge (comparable to interest)."],
    ["=", "Total of base monthly payments", "11,745.00", "6,450 + 5,295 = **11,745**"],
    ["÷", "Lease payments (number of payments)", "48", "**48 monthly payments** → the lease runs 4 years."],
    ["=", "Base monthly payment", "244.69", "11,745 ÷ 48 = **244.69**"],
    ["+", "Monthly sales/use tax", "12.25", "Monthly sales/use tax."],
    ["=", "Total monthly payment", "256.94", "244.69 + 12.25 = **256.94** per month."],
  ];
  const Y = i => 200 + i * 42;
  const valueOf = (v, x, y, delay) => g({ step: 1, anim: "fade", style: `--delay:${delay}s` }, text(x, y, v, { size: 22, fill: BLUE, anchor: "end" }));
  const rows = ROWS.map(([op, lab, val, tip], i) => g({ tip },
    g({ step: 1, anim: "fade", style: `--delay:${0.1 + i * 0.05}s` },
      text(50, Y(i), lab, { font: "title", size: 17, weight: i === 10 ? 900 : undefined }),
      `<path d="M${62 + lab.length * 8.9},${Y(i)} H545" stroke="${C.grey}" stroke-width="1.4" stroke-dasharray="1.5 5" stroke-linecap="round"/>`,
      text(566, Y(i), op, { font: "title", size: 20, anchor: "middle" }),
      `<path d="M585,${Y(i) + 6} H700" stroke="${C.ink}" stroke-width="1"/>`),
    valueOf(val, 695, Y(i) - 1, 0.6 + i * 0.12), hit(40, Y(i) - 26, 670, 38)));
  const callout = (step, x, y, s, toX, toY) => g({ step, anim: "fade", style: "--delay:.5s" },
    box(x, y, 345, 104, 10, "#fff5f5", { stroke: C.red, strokeWidth: 2 }),
    text(x + 18, y + 38, s, { size: 21, fill: C.red, lh: 1.3 }),
    arrow(x - 4, y + 52, toX, toY, { color: C.red, width: 2.2, head: 12, bend: -12 }));
  const mark = (step, x, y, w, h) => g({ step, anim: "draw", style: "--dur:.7s" }, rpath(`M${x},${y} H${x + w} V${y + h} H${x} Z`, { stroke: C.red, strokeWidth: 3, roughness: 1 }));
  const MY = 690;
  const body = [
    g({ step: 1, anim: "fade" },
      rpath("M20,20 H730 V880 H20 Z", { stroke: C.ink, strokeWidth: 1.8, roughness: 0.4, fill: "#fff", fillStyle: "solid" }),
      text(375, 62, "Federal Consumer Leasing Act Disclosures", { font: "title", size: 24, anchor: "middle" }),
      text(45, 105, "Lessor:", { font: "title", size: 16 }), `<path d="M110,108 H400" stroke="${C.ink}" stroke-width="1"/>`,
      text(118, 102, "Dealer or Leasing Company", { size: 20, fill: BLUE }),
      text(430, 105, "Lessee:", { font: "title", size: 16 }), `<path d="M495,108 H705" stroke="${C.ink}" stroke-width="1"/>`,
      text(505, 102, "J. Smith", { size: 20, fill: BLUE }),
      `<rect x="32" y="132" width="686" height="34" fill="#e9ecef"/>`,
      text(375, 155, "Your monthly payment is determined as shown below:", { font: "title", size: 17, anchor: "middle" })),
    ...rows,
    g({ tip: "**Mileage allowance**: 15,000 miles per year are included; every extra mile costs $0.15 at return." },
      g({ step: 1, anim: "fade", style: "--delay:.4s" },
        `<rect x="40" y="${MY}" width="670" height="80" fill="#f8f9fa" stroke="${C.ink}" stroke-width="1.2"/>`,
        text(55, MY + 30, "Excessive wear and use. You may be charged for mileage in", { font: "title", size: 17 }),
        text(55, MY + 62, "excess of", { font: "title", size: 17 }), `<path d="M140,${MY + 65} H235" stroke="${C.ink}" stroke-width="1"/>`,
        text(245, MY + 62, "miles per year at the rate of $", { font: "title", size: 17 }), `<path d="M505,${MY + 65} H560" stroke="${C.ink}" stroke-width="1"/>`,
        text(570, MY + 62, "per mile.", { font: "title", size: 17 })),
      valueOf("15,000", 228, MY + 60, 2), valueOf("0.15", 556, MY + 60, 2.1), hit(40, MY, 670, 80)),
    g({ step: 1, anim: "fade", style: "--delay:.45s", tip: "At the end of the lease the lessee may buy the car for the residual value." },
      text(50, 830, "Purchase option at end of lease term: $", { font: "title", size: 17 }), `<path d="M392,833 H520" stroke="${C.ink}" stroke-width="1"/>`,
      valueOf("12,350.00", 515, 828, 2.2), hit(40, 805, 670, 40)),
    // the three numbers we need for the residual value model
    mark(2, 36, Y(3) - 28, 678, 40),
    callout(2, 765, Y(3) - 120, "Residual value: the car's\nexpected value at lease end\n→ what our model predicts", 718, Y(3) - 10),
    mark(3, 36, Y(7) - 28, 678, 40),
    callout(3, 765, Y(7) - 60, "48 monthly payments\n→ age at return\n    ≈ 4 years", 718, Y(7) - 10),
    mark(4, 34, MY - 6, 682, 92),
    callout(4, 765, MY - 20, "15,000 miles × 4 years\n→ mileage at return\n    ≈ 60,000 miles", 718, MY + 40),
  ];
  figure({ name: "lease_contract", w: 1130, h: 900, outDir: OUT, title: "Sample lease contract",
    desc: "Lease disclosure form: the monthly payment calculation, the residual value (12,350), the lease term (48 payments ≈ 4 years) and the mileage allowance (15,000 miles per year).", body: body.join("\n") });
}

// =====================================================================================
// one_hot_encoding
// =====================================================================================
function oneHot() {
  resetSeed(341);
  const FUEL = ["gas", "diesel", "hybrid", "gas", "gas", "electric", "electric", "hybrid", "electric"];
  const CATS = ["gas", "diesel", "hybrid", "electric"];
  const COL = { gas: "#f08c00", diesel: "#495057", hybrid: "#2f9e44", electric: BLUE };
  const CX = { gas: 590, diesel: 690, hybrid: 795, electric: 905 };
  const Y = i => 118 + i * 38, FX = 155;
  const head = (x, y, s, fill = C.ink, anchor = "start") => text(x, y, s, { size: 28, fill, anchor });
  const body = [
    // left table
    g({ step: 1, anim: "fade" }, head(55, 72, "ID"), head(150, 72, "fuel"),
      line(50, 84, 275, 84, { strokeWidth: 2 }), line(130, 40, 132, 430, { strokeWidth: 2 })),
    ...FUEL.map((f, i) => g({ step: 1, anim: "fade", tip: `**ID ${i + 1}**: fuel = "${f}" – a text category, models cannot compute with it.`, style: `--delay:${0.1 + i * 0.06}s` },
      text(60, Y(i), String(i + 1), { size: 26 }), text(FX, Y(i), f, { size: 26, fill: COL[f] }), hit(50, Y(i) - 26, 230, 36))),
    // right table header
    g({ step: 2, anim: "fade" }, head(465, 72, "ID"), line(455, 84, 965, 84, { strokeWidth: 2 }), line(540, 40, 542, 430, { strokeWidth: 2 }),
      ...FUEL.map((_, i) => text(470, Y(i), String(i + 1), { size: 26 }))),
    ...CATS.map((c, j) => g({ step: 2, anim: "pop", style: `--delay:${0.2 + j * 0.15}s`, tip: `New binary column **fuel_${c}**: 1 if the car runs on ${c}, else 0.` },
      head(CX[c], 72, c, COL[c], "middle"), hit(CX[c] - 50, 40, 100, 44))),
    // the 1s travel from the category into its column
    ...FUEL.map((f, i) => g({ step: 3, anim: "move", style: `--from:translate(${FX + 30 - CX[f]}px,0);--delay:${i * 0.22}s;--dur:1s` },
      text(CX[f], Y(i), "1", { size: 28, fill: COL[f], anchor: "middle", weight: 700 }))),
    // zeros
    ...FUEL.map((f, i) => g({ step: 4, anim: "fade", style: `--delay:${i * 0.05}s`, tip: `**ID ${i + 1}**: ${f} → (${CATS.map(c => (c === f ? 1 : 0)).join(", ")})` },
      ...CATS.filter(c => c !== f).map(c => text(CX[c], Y(i), "0", { size: 26, fill: C.grey, anchor: "middle" })), hit(455, Y(i) - 26, 510, 36))),
    g({ step: 4, anim: "fade", style: "--delay:.7s", tip: "With `OneHotEncoder(drop='first')` one column can be dropped: it is implied by the others (avoids perfect multicollinearity in linear models)." },
      text(510, 470, "4 categories → 4 binary columns · exactly one 1 per row", { size: 22, fill: C.dl, anchor: "middle" }), hit(180, 445, 660, 40)),
  ];
  figure({ name: "one_hot_encoding", w: 1000, h: 500, outDir: OUT, title: "One-hot encoding",
    desc: "The categorical column fuel (gas, diesel, hybrid, electric) becomes four binary columns with exactly one 1 per row.", body: body.join("\n") });
}

rv();
mlPipelines();
vin();
leaseContract();
oneHot();

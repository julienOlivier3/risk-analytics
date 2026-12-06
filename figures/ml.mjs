// Interactive figures for module 1 (ML).  Run:  node figures/ml.mjs
import path from "node:path";
import { fileURLToPath } from "node:url";
import { aiMlDl } from "./timeline.mjs";
import { C, arrow, box, circle, curve, ellipse, figure, g, hat, hit, line, resetSeed, rpath, text } from "./lib.mjs";

const OUT = path.join(path.dirname(fileURLToPath(import.meta.url)), "..", "1_ml", "img");

// =====================================================================================
// 2) Marginal effect estimation vs. prediction
// =====================================================================================
function mulberry32(a) { return () => { a |= 0; a = a + 0x6D2B79F5 | 0; let t = Math.imul(a ^ a >>> 15, 1 | a); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; }; }
function prediction() {
  resetSeed(21);
  const rnd = mulberry32(7);
  const gauss = () => Math.sqrt(-2 * Math.log(rnd() + 1e-9)) * Math.cos(2 * Math.PI * rnd());
  const f = x => 0.13 + 0.33 / (1 + Math.exp((x - 0.55) * 22)) + 0.42 * Math.exp(-x * 7.5);
  const xs = Array.from({ length: 48 }, () => 0.02 + rnd() * 0.95).sort((a, b) => a - b);
  const data = xs.map(x => [x, Math.min(0.98, Math.max(0.04, f(x) + 0.055 * gauss()))]);
  // OLS
  const mx = data.reduce((s, d) => s + d[0], 0) / data.length, my = data.reduce((s, d) => s + d[1], 0) / data.length;
  const b = data.reduce((s, d) => s + (d[0] - mx) * (d[1] - my), 0) / data.reduce((s, d) => s + (d[0] - mx) ** 2, 0);
  const a = my - b * mx, lin = x => a + b * x;

  const panel = (ox, oy) => ({ X: x => ox + 18 + x * 545, Y: y => oy - 12 - y * 470 });
  const L = panel(62, 607), R = panel(760, 605);
  const axes = (ox, oy) => [arrow(ox, oy, ox, 92, { head: 14, width: 2.8 }), arrow(ox, oy, ox + 578, oy, { head: 14, width: 2.8 }),
    text(ox - 22, 105, "y", { size: 22 }), text(ox + 592, oy + 8, "x", { size: 22 })];
  const dots = (P, step) => data.map(([x, y], i) =>
    g({ step, anim: "pop", style: `--delay:${0.5 + i * 0.025}s` }, `<circle cx="${P.X(x).toFixed(1)}" cy="${P.Y(y).toFixed(1)}" r="8" fill="${C.ml}"/>`));

  const pointTip = "**Historical observations** (training data): pairs of a feature x and an outcome y.";
  // ----- left: marginal effect -----
  const x0 = 0.40, x1 = 0.54;
  const p0 = [L.X(x0), L.Y(lin(x0))], q = [L.X(x1), L.Y(lin(x0))], p1 = [L.X(x1), L.Y(lin(x1))];
  const left = [
    g({ tip: "**Research:** estimate the (causal) effect of x on y, i.e. the coefficient β̂.\nInterpretability matters most." }, hit(0, 20, 700, 620)),
    g({ step: 1, anim: "fade" }, text(345, 65, "Marginal Effect Estimation", { size: 30, anchor: "middle" })),
    g({ step: 1, anim: "draw", style: "--dur:.9s" }, ...axes(62, 607)),
    g({ tip: pointTip }, dots(L, 1)),
    g({ step: 2, anim: "draw", style: "--dur:1.4s", tip: "**Linear model:** one straight line for all data. Simple and interpretable – the slope is the marginal effect β̂." },
      line(L.X(-0.02), L.Y(lin(-0.02)), L.X(1.0), L.Y(lin(1.0)), { stroke: C.red, strokeWidth: 3, roughness: 0.6 })),
    g({ step: 2, anim: "fade", style: "--delay:1s" }, text(212, 160, "Linear Model", { size: 24, fill: C.red }),
      arrow(250, 178, L.X(0.2) + 4, L.Y(lin(0.2)) - 10, { color: C.red, bend: 12, head: 13 })),
    g({ step: 3, anim: "fade", style: "--dur:.8s", tip: "**Marginal effect:** if x increases by one unit (Δx), y changes by β̂ (Δy) – holding everything else constant." },
      `<path d="M${p0[0]},${p0[1]} H${q[0]}" stroke="${C.ink}" stroke-width="2.4" stroke-dasharray="5 6" fill="none"/>`,
      `<path d="M${q[0]},${q[1]} V${p1[1]}" stroke="${C.ink}" stroke-width="2.4" stroke-dasharray="5 6" fill="none"/>`,
      hit(p0[0], q[1] - 40, 150, p1[1] - q[1] + 60)),
    g({ step: 3, anim: "pop", style: "--delay:.7s" }, text((p0[0] + q[0]) / 2 - 14, q[1] - 12, "Δx", { font: "math", size: 28, cls: "halo" })),
    g({ step: 3, anim: "pop", style: "--delay:1s" }, text(q[0] + 12, (q[1] + p1[1]) / 2 + 12, "Δy =", { font: "math", size: 30, cls: "halo" }),
      hat(q[0] + 84, (q[1] + p1[1]) / 2 + 12, "β", { size: 34 })),
  ];

  // ----- right: prediction -----
  const curvePts = Array.from({ length: 70 }, (_, i) => { const x = -0.01 + i * 1.0 / 69; return [R.X(x), R.Y(f(x))]; });
  const xn = 1.0, Xn = R.X(xn), Yhat = R.Y(f(xn)), Yobs = R.Y(f(xn) + 0.045);
  const star = (x, y, r) => [0, 60, 120].map(a => { const t = a * Math.PI / 180; return line(x - r * Math.cos(t), y - r * Math.sin(t), x + r * Math.cos(t), y + r * Math.sin(t), { stroke: C.red, strokeWidth: 2.6, roughness: 0.3 }); }).join("");
  const right = [
    g({ tip: "**Business:** predict the outcome ŷ for new, unseen x as accurately as possible.\nAccuracy matters most." }, hit(700, 20, 800, 620)),
    g({ step: 4, anim: "fade" }, text(1062, 72, "Prediction", { size: 30, anchor: "middle" })),
    g({ step: 4, anim: "draw", style: "--dur:.9s" }, ...axes(760, 605)),
    g({ tip: pointTip }, dots(R, 4)),
    g({ step: 5, anim: "draw", style: "--dur:2s", tip: "**ML model:** flexible enough to capture non-linear patterns – but there is no single, interpretable coefficient any more." },
      curve(curvePts, { stroke: C.red, strokeWidth: 3, roughness: 0.4 })),
    g({ step: 5, anim: "fade", style: "--delay:1.4s" }, text(890, 200, "ML Model", { size: 24, fill: C.red }),
      arrow(905, 218, R.X(0.13) + 4, R.Y(f(0.13)) - 8, { color: C.red, bend: 14, head: 13 })),
    g({ step: 6, anim: "move", style: "--from:translate(0px,-160px);--dur:1s", tip: "**New, unseen data:** an observation the model has never seen – e.g. a car whose residual value we want to forecast." },
      `<circle cx="${Xn}" cy="${Yobs}" r="9" fill="${C.dl}"/>`, hit(Xn - 16, Yobs - 16, 32, 32)),
    g({ step: 6, anim: "fade", style: "--delay:.8s" }, text(Xn + 10, 440, "new, unseen data", { size: 22, anchor: "middle" }),
      arrow(Xn + 4, 452, Xn + 1, Yobs - 14, { bend: -10, head: 11 })),
    g({ step: 7, anim: "pop" }, text(Xn - 12, 642, "x", { font: "math", size: 30 }), text(Xn + 4, 652, "new", { font: "math", size: 15 })),
    g({ step: 7, anim: "growy", style: `--delay:.3s;--dur:.8s;--origin:${Xn}px 605px` },
      `<path d="M${Xn},${605} V${Yhat + 6}" stroke="${C.ink}" stroke-width="2.2" stroke-dasharray="4 6" fill="none"/>`),
    g({ step: 7, anim: "pop", style: "--delay:1.1s", tip: "**Prediction ŷ_new:** the model's estimate of the outcome for x_new – read off the fitted curve." },
      star(Xn, Yhat, 9), hit(Xn - 14, Yhat - 14, 28, 28)),
    g({ step: 7, anim: "fade", style: "--delay:1.4s" }, hat(Xn + 70, Yhat + 12, "y", { size: 34, sub: "new" }),
      arrow(Xn + 64, Yhat + 2, Xn + 15, Yhat + 1, { head: 11 })),
  ];

  figure({
    name: "prediction", w: 1500, h: 665, outDir: OUT, title: "Interpretability vs. Accuracy",
    desc: "Left: a linear model and its slope beta-hat (marginal effect). Right: a flexible ML model predicts y-hat for a new, unseen x.",
    body: [left, right].flat().join("\n"),
  });
}

// =====================================================================================
// 3) Leasing and residual value
// =====================================================================================
const CAR_BODY = "M4,62 C2,52 8,46 22,44 L78,38 C96,22 122,10 158,10 L176,10 C204,10 222,24 244,38 L252,40 C260,42 264,50 263,58 L262,66 C262,70 258,72 254,72 L10,72 C6,72 4,68 4,62 Z";
function car(x, y, { used = false, step, delay = 0 } = {}) {
  const bolts = [0, 72, 144, 216, 288].map(a => { const t = a * Math.PI / 180; return `<circle cx="${(7 * Math.cos(t)).toFixed(2)}" cy="${(7 * Math.sin(t)).toFixed(2)}" r="1.8" fill="${C.ink}"/>`; }).join("");
  const wheel = cx => g({ transform: `translate(${cx},72)` }, g({ cls: "spin" },
    `<circle r="22" fill="${C.ink}"/><circle r="13" fill="#dee2e6"/><circle r="11" fill="none" stroke="#adb5bd" stroke-width="1.5"/>`,
    bolts, `<circle r="3" fill="${C.ink}"/>`));
  return g({ transform: `translate(${x},${y})` },
    `<path d="${CAR_BODY}" fill="${C.ink}"/>`,
    `<path d="M94,38 C108,26 126,19 150,18 L152,38 Z M161,18 L172,18 C192,18 206,26 220,38 L162,38 Z" fill="#fff"/>`,
    `<path d="M156,42 L154,68" stroke="#fff" stroke-width="1.6"/><ellipse cx="255" cy="50" rx="4" ry="3" fill="#fff"/>`,
    used ? g({ step, anim: "fade", style: `--delay:${delay}s` },
      `<path d="M168,60 L182,55 L190,61 L203,54" stroke="#fff" stroke-width="1.8" fill="none" stroke-linejoin="round"/>`,
      `<path d="M30,52 L44,49" stroke="#fff" stroke-width="1.5"/>`) : "",
    wheel(62), wheel(206));
}
function leasingRv() {
  resetSeed(31);
  const AY = 490, T0 = 205, T1 = 1118;
  const coins = Array.from({ length: 8 }, (_, i) => {
    const x = 300 + i * 100;
    return g({ step: 3, anim: "pop", style: `--delay:${0.45 + i * 0.27}s` },
      `<circle cx="${x}" cy="${AY - 24}" r="14" fill="${C.ml}" stroke="${C.dl}" stroke-width="2"/>`,
      text(x, AY - 17, "$", { font: "title", size: 18, fill: "#fff", anchor: "middle" }));
  });
  const tag = g({ transform: "translate(1070,329) rotate(45)" },
    `<path d="M0,0 L-24,0" stroke="${C.ink}" stroke-width="2"/>`,
    `<path d="M-22,0 L-44,-27 L-132,-27 Q-138,-27 -138,-21 L-138,21 Q-138,27 -132,27 L-44,27 Z" fill="${C.dl}"/>`,
    `<circle cx="-40" cy="0" r="5" fill="#fff"/>`,
    text(-90, 11, "$ ?", { font: "title", size: 30, fill: "#fff", anchor: "middle" }));

  const body = [
    g({ step: 1, anim: "draw", style: "--dur:1.3s", tip: "**Lease term:** typically 2–4 years between handing over the new car and returning it." },
      arrow(10, AY, 1340, AY, { head: 16, width: 2.8 }), hit(10, AY - 12, 1330, 24)),
    g({ step: 1, anim: "fade", style: "--delay:1s" }, text(1356, AY + 10, "Time", { size: 28 })),
    // start of contract
    g({ step: 2, anim: "fade" }, line(T0, AY - 14, T0, AY + 14, { strokeWidth: 2.8 }),
      text(T0, AY + 52, "Beginning of\nlease contract", { font: "title", size: 24, anchor: "middle" })),
    g({ step: 2, anim: "pop", style: "--delay:.3s", tip: "**Lease contract:** the leasing company buys the car and sets the monthly instalments – which depend on the residual value it expects at the end." },
      rpath(`M${T0 - 22},398 H${T0 + 20} V452 H${T0 - 22} Z`, { strokeWidth: 2.4, fill: "#fff", fillStyle: "solid", roughness: 0.6 }),
      text(T0 - 1, 412, "LEASE", { font: "title", size: 9, anchor: "middle" }),
      line(T0 - 15, 422, T0 + 13, 422, { strokeWidth: 1.6, roughness: 0.4 }), line(T0 - 15, 431, T0 + 13, 431, { strokeWidth: 1.6, roughness: 0.4 }),
      line(T0 - 15, 440, T0 + 2, 440, { strokeWidth: 1.6, roughness: 0.4 }),
      `<path d="M${T0 + 30},420 L${T0 + 4},450 L${T0 + 1},458 L${T0 + 8},453 L${T0 + 34},424 Z" fill="${C.ink}"/>`,
      hit(T0 - 28, 392, 66, 70)),
    g({ step: 2, anim: "pop", style: "--delay:.6s", tip: "**New car** – owned by the leasing company, used by the customer." }, car(92, 272)),
    // the car is driven through the lease term; monthly instalments are paid
    g({ tip: "**Monthly instalments** cover the car's expected loss in value (purchase price − residual value) plus interest and margin." }, coins),
    g({ step: 3, anim: "move", style: "--from:translate(-898px,-18px);--dur:2.6s;--delay:.2s", tip: "**End of lease:** the customer returns the used car; the leasing company has to remarket it on the used-car market." },
      car(990, 290, { used: true, step: 4, delay: 0.2 })),
    // end of contract
    g({ step: 4, anim: "fade" }, line(T1, AY - 14, T1, AY + 14, { strokeWidth: 2.8 }),
      text(T1 + 2, AY + 57, "End of\nlease contract", { font: "title", size: 24, anchor: "middle" })),
    g({ step: 4, anim: "pop", style: "--delay:.3s", tip: "**Car return:** the customer hands the keys back to the leasing company." },
      g({ transform: `translate(${T1},428) rotate(-35)` },
        `<circle cx="-22" cy="0" r="13" fill="${C.ink}"/><circle cx="-22" cy="0" r="5" fill="#fff"/>`,
        `<path d="M-10,-4 H30 V4 H-10 Z M18,4 V12 H23 V4 Z M26,4 V10 H30 V4 Z" fill="${C.ink}"/>`),
      hit(T1 - 40, 395, 80, 66)),
    // residual value
    g({ step: 5, anim: "pendulum", style: "--origin:1070px 329px", tip: "**Residual value** = estimated value of the vehicle at the end of its lease term.\nUnknown when the contract is signed → it has to be forecast, e.g. with an ML model trained on historical remarketing data. Overestimate it and the leasing company makes a loss when selling the car." },
      tag),
    g({ step: 5, anim: "fade", style: "--delay:1.2s" }, text(1093, 36, "Residual\nValue", { size: 28, fill: C.dl, anchor: "middle", lh: 1.15 })),
    g({ step: 5, anim: "draw", style: "--delay:1.4s;--dur:.7s" }, arrow(1040, 54, 990, 222, { bend: 45, head: 15 })),
  ];

  figure({
    name: "leasing_rv", w: 1450, h: 610, outDir: OUT, title: "Leasing and residual value",
    desc: "A leased car on a timeline from the beginning to the end of the lease contract; its value at the end – the residual value – is unknown.",
    body: body.flat().join("\n"),
  });
}

aiMlDl({ name: "ai_ml_dl", outDir: OUT });
prediction();
leasingRv();

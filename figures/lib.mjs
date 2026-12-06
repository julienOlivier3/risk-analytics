// Building blocks for interactive, hand-drawn course figures (SVG + tiny runtime).
//
// A figure is a self-contained SVG file:
//   * hand-drawn shapes via rough.js (fixed seeds -> reproducible output),
//   * embedded subset fonts (Virgil = Excalidraw handwriting, Nunito = titles; both SIL OFL 1.1),
//   * a small runtime (<script>) that adds
//       - click-to-replay: the figure is shown complete; a click rebuilds it step by step,
//       - hover tooltips: elements with data-tip="..." explain themselves.
//   Without JavaScript (GitHub, <img>) the SVG simply shows the complete picture.
//
// Declarative animation API (attributes on <g> elements, never on elements with a transform attribute):
//   data-step="k"      element belongs to build step k (1..n)
//   class="fade"       fades in            class="pop"     pops in (scale)
//   class="draw"       strokes are drawn   class="move"    moves in from style="--from: translate(..)"
//   class="grow"       grows from style="--origin: x y" (user units)
//   class="topple"     rotates from style="--angle: ..; --origin: ..px ..px" (visible before)
//   class="pendulum"   swings in around style="--origin"
//   class="fall"       one-shot drop into a bin (invisible in the final state)
//   class="shift"      like move, but visible before (nest several for multi-stage paths)
//   class="growx|growy" grows along one axis from style="--origin"
//   data-until="k" [data-from="j"]  visible only in steps j..k (hidden in the final picture)
//   style="--delay: .4s; --dur: 1.2s"  timing per element
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import rough from "roughjs";

const HERE = path.dirname(fileURLToPath(import.meta.url));
const gen = rough.generator();

export const C = {
  ink: "#1e1e1e",
  ai: "#5ce6d4",       // light teal
  ml: "#20b49c",       // mid teal
  dl: "#05705e",       // dark green
  red: "#e03131",
  grey: "#868e96",
  paper: "#ffffff",
};

let seed = 1;
export const resetSeed = (s = 1) => { seed = s; };
const base = (o = {}) => ({ roughness: 1.1, bowing: 1, strokeWidth: 2.2, stroke: C.ink, seed: seed++, ...o });

function toSvg(drawable, extra = "") {
  return gen.toPaths(drawable).map(p =>
    `<path d="${p.d.replace(/(\.\d)\d+/g, "$1")}" stroke="${p.stroke}" stroke-width="${p.strokeWidth}" fill="${p.fill || "none"}" ` +
    `stroke-linecap="round" stroke-linejoin="round"${extra}/>`).join("");
}

// ---------- rough primitives ----------
export const line = (x1, y1, x2, y2, o) => toSvg(gen.line(x1, y1, x2, y2, base(o)));
export const rpath = (d, o) => toSvg(gen.path(d, base(o)));
export const circle = (cx, cy, d, o) => toSvg(gen.circle(cx, cy, d, base(o)));
export const ellipse = (cx, cy, w, h, o) => toSvg(gen.ellipse(cx, cy, w, h, base(o)));
export const curve = (pts, o) => toSvg(gen.curve(pts, base(o)));
export const linearPath = (pts, o) => toSvg(gen.linearPath(pts, base(o)));

export function roundedRectD(x, y, w, h, r) {
  return `M${x + r},${y} H${x + w - r} Q${x + w},${y} ${x + w},${y + r} V${y + h - r} Q${x + w},${y + h} ${x + w - r},${y + h} ` +
         `H${x + r} Q${x},${y + h} ${x},${y + h - r} V${y + r} Q${x},${y} ${x + r},${y} Z`;
}

/** Rounded box: smooth solid fill + hand-drawn outline (Excalidraw look). */
export function box(x, y, w, h, r, fill, o = {}) {
  const d = roundedRectD(x, y, w, h, r);
  return `<path d="${d}" fill="${fill}" stroke="none"/>` + rpath(d, { roughness: 0.8, ...o });
}

/** Hand-drawn arrow along a quadratic curve from (x1,y1) to (x2,y2) bending by `bend` px. */
export function arrow(x1, y1, x2, y2, { bend = 0, head = 16, color = C.ink, width = 2.2, rough: r = 1 } = {}) {
  const mx = (x1 + x2) / 2, my = (y1 + y2) / 2;
  const len = Math.hypot(x2 - x1, y2 - y1) || 1;
  const nx = -(y2 - y1) / len, ny = (x2 - x1) / len;
  const cx = mx + nx * bend, cy = my + ny * bend;
  const d = bend ? `M${x1},${y1} Q${cx},${cy} ${x2},${y2}` : `M${x1},${y1} L${x2},${y2}`;
  const ang = Math.atan2(y2 - (bend ? cy : y1), x2 - (bend ? cx : x1));
  const a1 = ang + Math.PI - 0.45, a2 = ang + Math.PI + 0.45;
  const o = { stroke: color, strokeWidth: width, roughness: r };
  return rpath(d, o) + line(x2, y2, x2 + head * Math.cos(a1), y2 + head * Math.sin(a1), o) +
         line(x2, y2, x2 + head * Math.cos(a2), y2 + head * Math.sin(a2), o);
}

// ---------- text ----------
const esc = s => String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
export { esc };

/** Multi-line text. font: "hand" | "title" | "math". */
export function text(x, y, str, { font = "hand", size = 18, fill = C.ink, anchor = "start", lh = 1.25, weight, cls = "", extra = "" } = {}) {
  const lines = String(str).split("\n");
  const sub = l => esc(l).replace(/_\{([^}]*)\}/g, (_, t) => `<tspan dy="${(size * 0.28).toFixed(1)}" font-size="${(size * 0.62).toFixed(1)}">${t}</tspan><tspan dy="${(-size * 0.28).toFixed(1)}">​</tspan>`);
  const tspans = lines.map((l, i) => `<tspan x="${x}" dy="${i ? size * lh : 0}">${sub(l)}</tspan>`).join("");
  return `<text class="${font}${cls ? " " + cls : ""}" x="${x}" y="${y}" font-size="${size}" fill="${fill}" text-anchor="${anchor}"` +
         `${weight ? ` font-weight="${weight}"` : ""} ${extra}>${tspans}</text>`;
}

/** Math symbol with a hand-drawn hat, e.g. hat(x, y, "β") or hat(x, y, "y", {sub: "new"}). */
export function hat(x, y, sym, { size = 30, fill = C.ink, sub = "" } = {}) {
  const w = size * 0.5;
  const hy = y - size * 0.82;
  return text(x, y, sym, { font: "math", size, fill }) +
    `<path d="M${x + w * 0.12},${hy + 6} L${x + w * 0.55},${hy - 2} L${x + w * 0.98},${hy + 6}" stroke="${fill}" stroke-width="2" fill="none" stroke-linecap="round" stroke-linejoin="round"/>` +
    (sub ? text(x + w * 1.05, y + size * 0.3, sub, { font: "math", size: size * 0.5, fill }) : "");
}

// ---------- structure ----------
/** <g> with optional step / animation / tooltip. */
export function g({ step, anim, tip, cls = "", style = "", transform, extra = "" } = {}, ...children) {
  const classes = [anim, cls].filter(Boolean).join(" ");
  return `<g${classes ? ` class="${classes}"` : ""}${step ? ` data-step="${step}"` : ""}` +
         `${tip ? ` data-tip="${esc(tip)}"` : ""}${style ? ` style="${style}"` : ""}` +
         `${transform ? ` transform="${transform}"` : ""} ${extra}>${children.flat().join("")}</g>`;
}

/** Invisible hover target (rect). */
export const hit = (x, y, w, h) => `<rect x="${x}" y="${y}" width="${w}" height="${h}" fill="transparent"/>`;

// ---------- fonts, css, runtime ----------
const font64 = f => fs.readFileSync(path.join(HERE, "fonts", f)).toString("base64");

const CSS = `
@font-face{font-family:'IfigHand';src:url(data:font/woff2;base64,${font64("virgil.woff2")}) format('woff2');}
@font-face{font-family:'IfigTitle';src:url(data:font/woff2;base64,${font64("nunito700.woff2")}) format('woff2');font-weight:700;}
svg.ifig{-webkit-user-select:none;user-select:none;max-width:100%;height:auto;cursor:pointer;overflow:visible}
svg.ifig .hand{font-family:'IfigHand','Segoe Print','Comic Sans MS',cursive}
svg.ifig .title{font-family:'IfigTitle','Nunito','Segoe UI',sans-serif;font-weight:700}
svg.ifig .math{font-family:'Cambria Math','Cambria','Times New Roman',serif;font-style:italic}
svg.ifig [data-step]{transition:opacity .6s ease var(--delay,0s),transform var(--dur,.8s) cubic-bezier(.34,1.4,.64,1) var(--delay,0s)}
svg.ifig .draw path{transition:stroke-dashoffset var(--dur,1.2s) ease-in-out var(--delay,0s)}
svg.ifig .draw text,svg.ifig .draw path[stroke="none"]{transition:opacity .4s calc(var(--delay,0s) + var(--dur,1.2s) * .6)}
svg.ifig .draw.pre text,svg.ifig .draw.pre path[stroke="none"]{opacity:0;transition:none}
svg.ifig.noanim *{transition:none!important;animation:none!important}
svg.ifig .fade.pre{opacity:0}
svg.ifig .pop{transform-box:fill-box;transform-origin:center}
svg.ifig .pop.pre{opacity:0;transform:scale(.15)}
svg.ifig .move{transition:transform var(--dur,1.6s) cubic-bezier(.45,0,.3,1) var(--delay,0s),opacity .3s}
svg.ifig .move.pre{transform:var(--from);opacity:0}
svg.ifig .shift{transition:transform var(--dur,1.2s) cubic-bezier(.45,0,.3,1) var(--delay,0s)}
svg.ifig .shift.pre{transform:var(--from)}
svg.ifig .grow{transform-box:view-box;transform-origin:var(--origin,0 0);transition:transform var(--dur,.9s) cubic-bezier(.3,1.25,.6,1) var(--delay,0s),opacity .4s var(--delay,0s)}
svg.ifig .grow.pre{transform:scale(.02);opacity:0}
svg.ifig .growy{transform-box:view-box;transform-origin:var(--origin,0 0);transition:transform var(--dur,.8s) ease-out var(--delay,0s),opacity .2s var(--delay,0s)}
svg.ifig .growy.pre{transform:scaleY(0);opacity:0}
svg.ifig .growx{transform-box:view-box;transform-origin:var(--origin,0 0);transition:transform var(--dur,.8s) cubic-bezier(.3,1.1,.6,1) var(--delay,0s),opacity .2s var(--delay,0s)}
svg.ifig .growx.pre{transform:scaleX(0);opacity:0}
svg.ifig [data-until]{opacity:0;transition:opacity .5s}
svg.ifig [data-until].on{opacity:1}
svg.ifig .halo{paint-order:stroke;stroke:#fff;stroke-width:6px;stroke-linejoin:round}
svg.ifig .topple{transform-box:view-box;transform-origin:var(--origin);transition:transform var(--dur,.9s) cubic-bezier(.6,0,.9,.6) var(--delay,0s)}
svg.ifig .topple.pre{transform:rotate(var(--angle))}
svg.ifig .pendulum{transform-box:view-box;transform-origin:var(--origin)}
svg.ifig .pendulum.pre{opacity:0}
svg.ifig .pendulum:not(.pre){animation:ifig-swing 2s ease-out var(--delay,0s) both}
@keyframes ifig-swing{0%{transform:rotate(-75deg);opacity:0}8%{opacity:1}35%{transform:rotate(22deg)}55%{transform:rotate(-11deg)}72%{transform:rotate(5deg)}86%{transform:rotate(-2deg)}100%{transform:rotate(0)}}
svg.ifig .fall{opacity:0}
svg.ifig .fall:not(.pre){animation:ifig-fall 1.3s ease-in var(--delay,0s) both}
@keyframes ifig-fall{0%{transform:translate(0,0) rotate(0);opacity:1}70%{opacity:1}100%{transform:var(--to);opacity:0}}
svg.ifig .spin{transform-box:fill-box;transform-origin:center}
svg.ifig .move:not(.pre) .spin{animation:ifig-spin var(--dur,1.6s) cubic-bezier(.45,0,.3,1) var(--delay,0s)}
@keyframes ifig-spin{from{transform:rotate(-1080deg)}to{transform:rotate(0)}}
svg.ifig [data-tip]{cursor:help}
svg.ifig .hot{filter:drop-shadow(0 0 5px rgba(5,112,94,.75))}
svg.ifig .ifig-ctrl text{font-family:'IfigTitle','Nunito','Segoe UI',sans-serif;font-weight:700}
svg.ifig .ifig-btn:hover rect{fill:#e6fcf5}
svg.ifig .ifig-tip div{font-family:'IfigHand','Segoe Print',cursive;font-size:19px;line-height:1.35;color:${C.ink};background:#fff;border:2px solid ${C.ink};border-radius:10px;padding:9px 13px;box-shadow:4px 4px 0 rgba(5,112,94,.35);display:inline-block;max-width:330px;text-align:left}
svg.ifig .ifig-tip b{font-family:'IfigTitle','Nunito',sans-serif;color:${C.dl}}
`;

// Runtime: generic, initialises every not-yet-initialised svg.ifig on the page (safe to include many times).
const RUNTIME = String.raw`
(function () {
  function init(svg) {
    if (svg.getAttribute("data-ready")) return;
    svg.setAttribute("data-ready", "1");
    var items = Array.prototype.slice.call(svg.querySelectorAll("[data-step]"));
    var n = 0; items.forEach(function (e) { n = Math.max(n, +e.getAttribute("data-step")); });
    var cur = n, label = svg.querySelector(".ifig-label"), vb = svg.viewBox.baseVal;
    var draws = Array.prototype.slice.call(svg.querySelectorAll(".draw path"));
    var untils = Array.prototype.slice.call(svg.querySelectorAll("[data-until]"));   // visible only from data-from to data-until
    draws.forEach(function (p) { var L = p.getTotalLength() + 1; p.style.strokeDasharray = L + " " + L; p.style.strokeDashoffset = 0; p._L = L; });
    function setLabel() {
      if (!label) return;
      label.textContent = cur >= n ? "▶ Click to build up step by step" : "Step " + cur + " / " + n + "  ·  click to continue";
    }
    function show(k) {
      cur = k;
      items.forEach(function (e) { e.classList.toggle("pre", +e.getAttribute("data-step") > k); });
      untils.forEach(function (e) { e.classList.toggle("on", k >= +(e.getAttribute("data-from") || 1) && k <= +e.getAttribute("data-until")); });
      draws.forEach(function (p) { var st = p.closest("[data-step]"); p.style.strokeDashoffset = st && +st.getAttribute("data-step") > k ? p._L : 0; });
      setLabel();
    }
    function instant(k) { svg.classList.add("noanim"); show(k); svg.getBoundingClientRect(); }
    svg.addEventListener("click", function (ev) {
      if (ev.target.closest && ev.target.closest(".ifig-reset")) { instant(n); return; }
      if (cur >= n) {
        instant(0);
        requestAnimationFrame(function () { requestAnimationFrame(function () { svg.classList.remove("noanim"); show(1); }); });
      } else { svg.classList.remove("noanim"); show(cur + 1); }
    });
    // ----- tooltips -----
    var fo = svg.querySelector(".ifig-tip"), box = fo && fo.firstChild, hot = null;
    function pt(ev) { var p = svg.createSVGPoint(); p.x = ev.clientX; p.y = ev.clientY; return p.matrixTransform(svg.getScreenCTM().inverse()); }
    function hide() { if (hot) hot.classList.remove("hot"); hot = null; if (fo) fo.setAttribute("visibility", "hidden"); }
    svg.addEventListener("mousemove", function (ev) {
      var el = ev.target.closest ? ev.target.closest("[data-tip]") : null;
      if (!el || !svg.contains(el) || ev.target.closest(".pre")) { hide(); return; }
      if (el !== hot) {
        if (hot) hot.classList.remove("hot");
        hot = el; el.classList.add("hot");
        box.innerHTML = el.getAttribute("data-tip").replace(/\*\*(.+?)\*\*/g, "<b>$1</b>").replace(/\n/g, "<br/>");
        fo.setAttribute("width", 380); fo.setAttribute("height", 600);   // room to lay out before measuring
      }
      var p = pt(ev), w = box.offsetWidth + 8, h = box.offsetHeight + 8;
      var x = p.x + 18, y = p.y + 18;
      if (x + w > vb.x + vb.width) x = p.x - w - 10;
      if (y + h > vb.y + vb.height) y = p.y - h - 10;
      fo.setAttribute("x", Math.max(vb.x, x)); fo.setAttribute("y", Math.max(vb.y, y));
      fo.setAttribute("width", w); fo.setAttribute("height", h); fo.setAttribute("visibility", "visible");
    });
    svg.addEventListener("mouseleave", hide);
    setLabel();
  }
  function boot() { Array.prototype.forEach.call(document.querySelectorAll("svg.ifig"), init); }
  boot(); [50, 300, 1000, 3000].forEach(function (t) { setTimeout(boot, t); });
})();
`;

/** Assemble and write a figure. Body height h; a control bar is added below. */
export function figure({ name, w, h, title, desc = "", body, outDir }) {
  const H = h + 46;
  const svg = `<svg xmlns="http://www.w3.org/2000/svg" class="ifig noanim" data-fig="${name}" viewBox="0 0 ${w} ${H}" width="${w}" height="${H}" role="img" aria-label="${esc(title)}">
<title>${esc(title)}</title>${desc ? `<desc>${esc(desc)}</desc>` : ""}
<style>${CSS}</style>
<rect x="0" y="0" width="${w}" height="${H}" fill="${C.paper}"/>
${body}
<g class="ifig-ctrl">
  <text class="ifig-label" x="${w - 70}" y="${H - 14}" font-size="19" fill="${C.grey}" text-anchor="end">▶ Click to build up step by step</text>
  <g class="ifig-btn ifig-reset" data-tip="Show the complete picture"><rect x="${w - 54}" y="${H - 40}" width="44" height="34" rx="8" fill="#fff" stroke="${C.grey}" stroke-width="1.5"/>
  <text x="${w - 32}" y="${H - 15}" font-size="22" fill="${C.grey}" text-anchor="middle">↺</text></g>
</g>
<foreignObject class="ifig-tip" x="0" y="0" width="10" height="10" visibility="hidden" pointer-events="none"><div xmlns="http://www.w3.org/1999/xhtml"></div></foreignObject>
<script><![CDATA[${RUNTIME}]]></script>
</svg>
`;
  const out = path.join(outDir, `${name}.svg`);
  fs.writeFileSync(out, svg, "utf-8");
  console.log(`${out}  (${(svg.length / 1024).toFixed(0)} KB)`);
}

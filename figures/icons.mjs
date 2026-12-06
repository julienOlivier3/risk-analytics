// Shared hand-drawn icons: small cars, price tags, tree nodes and branches (ML); person, robot, database, globe (GenAI).
import { C, arrow, box, circle, esc, g, line, rpath, text } from "./lib.mjs";

export const CAR_COLORS = { red: "#f03e3e", blue: "#4c6ef5", lilac: "#d0bfff", orange: "#fd7e14", grey: "#868e96", white: "#f1f3f5" };

/** Small side-view car (≈48×26 at s=1), top-left corner at (x,y). type: sedan | pickup | van | suv */
export function car(x, y, type = "sedan", color = CAR_COLORS.red, s = 1) {
  const glass = "#d0ebff", tyre = "#343a40";
  const bodies = {
    sedan: ["M2,20 Q1,13 8,12 L14,11 L20,5 L32,5 L38,11 L44,12 Q47,13 47,18 L47,20 Z", "M17,11 L22,7 L30,7 L34,11 Z"],
    pickup: ["M2,20 L2,12 L21,12 L23,5 L33,5 L37,12 L45,13 Q47,14 47,18 L47,20 Z", "M25,7 L32,7 L35,11 L24,11 Z"],
    van: ["M2,20 L2,6 Q2,3 6,3 L35,3 Q39,3 42,9 L46,12 Q47,13 47,17 L47,20 Z", "M6,6 H14 V11 H6 Z M17,6 H25 V11 H17 Z M28,6 H35 L39,11 H28 Z"],
    suv: ["M2,20 L2,8 Q2,5 6,5 L33,5 L40,11 L45,12 Q47,13 47,17 L47,20 Z", "M6,7 H16 V11 H6 Z M19,7 H31 L36,11 H19 Z"],
  };
  const [body, win] = bodies[type];
  const rack = type === "suv" ? `<path d="M8,3 H30" stroke="${C.ink}" stroke-width="1.6"/>` : "";
  const outline = type === "van" ? "#7950f2" : C.ink;
  return `<g transform="translate(${x},${y}) scale(${s})">${rack}` +
    `<path d="${body}" fill="${color}" stroke="${outline}" stroke-width="1.4" stroke-linejoin="round"/>` +
    `<path d="${win}" fill="${glass}" stroke="${outline}" stroke-width="1"/>` +
    `<circle cx="12" cy="20" r="4.6" fill="${tyre}"/><circle cx="12" cy="20" r="1.8" fill="#ced4da"/>` +
    `<circle cx="37" cy="20" r="4.6" fill="${tyre}"/><circle cx="37" cy="20" r="1.8" fill="#ced4da"/></g>`;
}

/** Yellow price tag (or another color) rotated by `rot`, anchored at its hole (x,y). */
export function tag(x, y, label, { rot = -38, fill = "#ffd43b", stroke = "#f08c00", ink = C.ink, size = 12, w = 44 } = {}) {
  return `<g transform="translate(${x},${y}) rotate(${rot})">` +
    `<path d="M0,0 L9,-9 L${w},-9 Q${w + 3},-9 ${w + 3},-6 L${w + 3},6 Q${w + 3},9 ${w},9 L9,9 Z" fill="${fill}" stroke="${stroke}" stroke-width="1.4" stroke-linejoin="round"/>` +
    `<circle cx="7" cy="0" r="2.2" fill="#fff" stroke="${stroke}" stroke-width="1"/>` +
    `<text class="title" x="${(w + 12) / 2}" y="${size * 0.36}" font-size="${size}" fill="${ink}" text-anchor="middle">${esc(label)}</text></g>`;
}

/** Car with price tag, top-left at (x,y). */
export function pricedCar(x, y, c, label, opts = {}) {
  return car(x, y, c.type, c.color) + tag(x + 36, y + 2, label ?? `$${c.price}k`, opts);
}

/** Decision node: circle with (multi-line) condition. */
export function node(cx, cy, label, { r = 42, size = 15, fill = "#fff", stroke = C.dl } = {}) {
  const lines = label.split("\n");
  return circle(cx, cy, 2 * r, { stroke, strokeWidth: 2.6, fill, fillStyle: "solid", roughness: 0.8 }) +
    text(cx, cy - (lines.length - 1) * size * 0.62 + size * 0.35, label, { size, anchor: "middle", fill: stroke, lh: 1.2 });
}

/** Branch arrow from a node edge to a child with a Yes/No label. */
export function branch(x1, y1, x2, y2, label, { side = 1, size = 18 } = {}) {
  const mx = (x1 + x2) / 2, my = (y1 + y2) / 2;
  return arrow(x1, y1, x2, y2, { color: C.dl, width: 2.4, head: 12 }) +
    text(mx + side * 34, my - 6, label, { size, anchor: "middle" });
}

// ---------- people, bots, data stores ----------
export function person(x, y) {   // waving person, ≈ 90 × 100, top-left
  return [
    rpath(`M${x + 10},${y + 100} Q${x + 10},${y + 55} ${x + 50},${y + 55} Q${x + 90},${y + 55} ${x + 90},${y + 100} Z`, { fill: "#9775fa", fillStyle: "solid", stroke: "#5f3dc4", strokeWidth: 2, roughness: 0.6 }),
    rpath(`M${x + 22},${y + 70} L${x + 8},${y + 22}`, { stroke: "#5f3dc4", strokeWidth: 9, roughness: 0.4 }),
    `<circle cx="${x + 7}" cy="${y + 16}" r="9" fill="#fcc419"/>`,
    circle(x + 50, y + 34, 46, { fill: "#fcc419", fillStyle: "solid", stroke: "#e67700", strokeWidth: 2, roughness: 0.5 }),
    `<path d="M${x + 28},${y + 30} Q${x + 32},${y + 6} ${x + 52},${y + 9} Q${x + 74},${y + 10} ${x + 74},${y + 34} Q${x + 66},${y + 18} ${x + 52},${y + 20} Q${x + 36},${y + 20} ${x + 28},${y + 30} Z" fill="#e67700"/>`,
    `<circle cx="${x + 42}" cy="${y + 35}" r="3" fill="${C.ink}"/><circle cx="${x + 58}" cy="${y + 35}" r="3" fill="${C.ink}"/>`,
    `<path d="M${x + 42},${y + 45} Q${x + 50},${y + 52} ${x + 58},${y + 45}" stroke="${C.ink}" stroke-width="2" fill="none" stroke-linecap="round"/>`].join("");
}
export function robot(x, y) {    // ≈ 70 × 80, top-left
  return [
    line(x + 12, y + 18, x + 12, y + 4, { strokeWidth: 2, stroke: "#f06595", roughness: 0.3 }), `<circle cx="${x + 12}" cy="${y + 3}" r="4" fill="#f06595"/>`,
    line(x + 58, y + 18, x + 58, y + 4, { strokeWidth: 2, stroke: "#f06595", roughness: 0.3 }), `<circle cx="${x + 58}" cy="${y + 3}" r="4" fill="#f06595"/>`,
    `<rect x="${x + 25}" y="${y + 8}" width="20" height="7" rx="3" fill="#fcc419"/>`,
    box(x + 4, y + 14, 62, 62, 18, "#e5dbff", { stroke: "#7048e8", strokeWidth: 2 }),
    `<rect x="${x + 12}" y="${y + 26}" width="46" height="22" rx="10" fill="#343a40"/>`,
    `<rect x="${x + 21}" y="${y + 30}" width="7" height="14" rx="3.5" fill="#4dabf7"/><rect x="${x + 42}" y="${y + 30}" width="7" height="14" rx="3.5" fill="#4dabf7"/>`,
    `<rect x="${x + 27}" y="${y + 56}" width="16" height="6" rx="3" fill="#343a40"/>`].join("");
}
export function dbIcon(x, y, badge, s = 1) {   // small database cylinder with a badge (clock | lock | globe)
  const k = v => v * s;
  const disk = (dy) => `<path d="M${x},${y + k(dy)} a${k(11)},${k(4)} 0 0 0 ${k(22)},0 v${k(6)} a${k(11)},${k(4)} 0 0 1 ${-k(22)},0 Z" fill="${C.ink}"/>`;
  const b = { clock: `<circle cx="${x + k(23)}" cy="${y - k(2)}" r="${k(7)}" fill="#fff" stroke="${C.ink}" stroke-width="1.3"/><path d="M${x + k(23)},${y - k(6)} V${y - k(2)} H${x + k(26)}" stroke="${C.ink}" stroke-width="1.3" fill="none"/>`,
    lock: `<rect x="${x + k(17)}" y="${y - k(4)}" width="${k(12)}" height="${k(9)}" rx="1.5" fill="#fff" stroke="${C.ink}" stroke-width="1.3"/><path d="M${x + k(19.5)},${y - k(4)} v${-k(3)} a${k(3.5)},${k(3.5)} 0 0 1 ${k(7)},0 v${k(3)}" stroke="${C.ink}" stroke-width="1.3" fill="none"/>`,
    globe: "" }[badge] || "";
  return badge === "globe" ? globe(x + k(11), y + k(10), k(13)) :
    `<ellipse cx="${x + k(11)}" cy="${y}" rx="${k(11)}" ry="${k(4)}" fill="${C.ink}"/>` + disk(3) + disk(11) + disk(19) + b;
}
export function globe(cx, cy, r, col = C.ink) {
  return `<g fill="none" stroke="${col}" stroke-width="1.4"><circle cx="${cx}" cy="${cy}" r="${r}"/><ellipse cx="${cx}" cy="${cy}" rx="${r * 0.45}" ry="${r}"/>` +
    `<path d="M${cx - r},${cy} H${cx + r} M${cx - r * 0.85},${cy - r * 0.5} H${cx + r * 0.85} M${cx - r * 0.85},${cy + r * 0.5} H${cx + r * 0.85}"/></g>`;
}

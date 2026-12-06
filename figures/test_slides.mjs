// Dev test: open slides.html, go to the slide of each figure, click through the steps, hover.
import path from "node:path";
import puppeteer from "puppeteer-core";
const [, , file, outDir, ...figs] = process.argv;
const b = await puppeteer.launch({ executablePath: "C:/Program Files/Google/Chrome/Application/chrome.exe", headless: "new" });
const p = await b.newPage(); await p.setViewport({ width: 1440, height: 900 });
const errors = []; p.on("pageerror", e => errors.push(e.message));
await p.goto("file:///" + path.resolve(file).split(path.sep).join("/"), { waitUntil: "load" });
await new Promise(r => setTimeout(r, 1500));
const sleep = ms => new Promise(r => setTimeout(r, ms));
for (const fig of figs) {
  const ok = await p.evaluate(f => {
    const svg = document.querySelector(`svg.ifig[data-fig="${f}"]`); if (!svg) return "missing";
    const sec = svg.closest("section"), top = sec.parentElement.closest("section") || sec;
    const h = [...document.querySelectorAll(".slides > section")].indexOf(top), v = top === sec ? 0 : [...top.children].filter(e => e.tagName === "SECTION").indexOf(sec);
    location.hash = `#/${h}/${v}`; return `h=${h} v=${v} ready=` + svg.getAttribute("data-ready");
  }, fig);
  console.log(fig, ok);
  await sleep(1200);
  await p.evaluate(f => {   // reveal the slide's fragments and scroll the figure into view
    const svg = document.querySelector(`svg.ifig[data-fig="${f}"]`);
    svg.closest("section").querySelectorAll(".fragment").forEach(e => e.classList.add("visible"));
    svg.scrollIntoView({ block: "center" });
  }, fig);
  await sleep(800);
  await p.screenshot({ path: path.join(outDir, `slides_${fig}_full.png`) });
  const svgEl = await p.$(`svg.ifig[data-fig="${fig}"]`); const bx = await svgEl.boundingBox();
  await p.mouse.click(bx.x + bx.width / 2, bx.y + bx.height / 2); await sleep(2500);   // step 1
  await p.mouse.click(bx.x + bx.width / 2, bx.y + bx.height / 2); await sleep(3000);   // step 2
  await p.screenshot({ path: path.join(outDir, `slides_${fig}_step2.png`) });
  const label = await p.$eval(`svg.ifig[data-fig="${fig}"] .ifig-label`, e => e.textContent);
  const idx = await p.evaluate(() => location.hash);
  console.log("  after 2 clicks:", label, "slide", idx);
  await p.mouse.click(bx.x + bx.width - 12, bx.y + bx.height - 12); await sleep(400);    // reset
  await p.mouse.move(bx.x + bx.width * 0.25, bx.y + bx.height * 0.5); await sleep(400);
  await p.screenshot({ path: path.join(outDir, `slides_${fig}_hover.png`) });
}
console.log(errors.length ? "ERRORS: " + errors.join(" | ") : "no JS errors");
await b.close();

// Dev test: open a notebook in a running JupyterLab and check how the figure outputs render.
//   node _test_lab.mjs <notebook-url> <outDir> <tag>
import path from "node:path";
import puppeteer from "puppeteer-core";
const [, , url, outDir, tag] = process.argv;
const b = await puppeteer.launch({ executablePath: "C:/Program Files/Google/Chrome/Application/chrome.exe", headless: "new" });
const p = await b.newPage(); await p.setViewport({ width: 1500, height: 1100 });
const sleep = ms => new Promise(r => setTimeout(r, ms));
await p.goto(url + (url.includes("?") ? "&" : "?") + "reset", { waitUntil: "networkidle2", timeout: 90000 });
await p.waitForSelector(".jp-OutputArea-output", { timeout: 60000 });
await sleep(3000);
const state = () => p.evaluate(() => JSON.stringify({
  outputs: document.querySelectorAll(".jp-OutputArea-output").length,
  svgs: [...document.querySelectorAll("svg.ifig")].map(s => s.dataset.fig + ":" + s.getAttribute("data-ready")),
  imgs: [...document.querySelectorAll(".jp-OutputArea-output img")].map(i => i.alt + ":" + (i.complete && i.naturalWidth > 0 ? "loaded" : "broken")),
  trust: (document.querySelector("[title*='rusted']") || {}).title,
}));
console.log(tag, await state());
const first = await p.$(".jp-OutputArea-output");
await first.evaluate(e => e.scrollIntoView({ block: "start" }));
await sleep(800);
await p.screenshot({ path: path.join(outDir, `lab_${tag}.png`) });
const svg = await p.$("svg.ifig");
if (svg) {
  const bx = await svg.boundingBox();
  await p.mouse.click(bx.x + bx.width / 2, bx.y + 10); await sleep(2500);
  console.log("  label after click:", await svg.$eval(".ifig-label", e => e.textContent));
  await p.mouse.move(bx.x + bx.width * 0.22, bx.y + bx.height * 0.5); await sleep(600);
  await p.screenshot({ path: path.join(outDir, `lab_${tag}_click.png`) });
}
await b.close();

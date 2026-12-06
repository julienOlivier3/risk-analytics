// Dev tool: render an interactive figure in headless Chrome and save screenshots of
// the final state, every build step (after its animations) and a hover tooltip.
//   node figures/shoot.mjs <file.svg|file.html> <outDir> [hoverX,hoverY ...]
import fs from "node:fs";
import path from "node:path";
import puppeteer from "puppeteer-core";

const [, , file, outDir, ...hovers] = process.argv;
const CHROME = "C:/Program Files/Google/Chrome/Application/chrome.exe";
fs.mkdirSync(outDir, { recursive: true });
const name = path.basename(file).replace(/\.\w+$/, "");
const browser = await puppeteer.launch({ executablePath: CHROME, headless: "new" });
const page = await browser.newPage();
await page.setViewport({ width: 1600, height: 900, deviceScaleFactor: 1 });
const errors = [];
page.on("pageerror", e => errors.push(e.message));
page.on("console", m => m.type() === "error" && errors.push(m.text()));
await page.goto("file:///" + path.resolve(file).replace(/\\/g, "/"));
await new Promise(r => setTimeout(r, 800));
const svg = await page.$("svg.ifig");
const shot = async tag => { await svg.screenshot({ path: path.join(outDir, `${name}_${tag}.png`) }); };
await shot("full");
const n = await page.evaluate(() => Math.max(...[...document.querySelectorAll("svg.ifig [data-step]")].map(e => +e.dataset.step)));
const box = await svg.boundingBox();
for (let k = 1; k <= n; k++) {
  await page.mouse.click(box.x + 5, box.y + 5);
  await new Promise(r => setTimeout(r, 900));
  if (k === 1 || k === n) await shot(`step${k}_mid`);
  await new Promise(r => setTimeout(r, 3200));
  await shot(`step${k}`);
  const label = await page.$eval("svg.ifig .ifig-label", e => e.textContent);
  console.log(`step ${k}/${n}: ${label}`);
}
await page.mouse.click(box.x + 5, box.y + 5);       // back to the full picture? (no: restarts at step 1)
await new Promise(r => setTimeout(r, 300));
await page.mouse.click(box.x + box.width - 30, box.y + box.height - 20);   // reset button
await new Promise(r => setTimeout(r, 300));
console.log("after reset:", await page.$eval("svg.ifig .ifig-label", e => e.textContent));
const vb = await page.evaluate(() => { const v = document.querySelector("svg.ifig").viewBox.baseVal; return [v.width, v.height]; });
for (const [i, h] of hovers.entries()) {
  const [hx, hy] = h.split(",").map(Number);
  await page.mouse.move(box.x + hx * box.width / vb[0], box.y + hy * box.height / vb[1]);
  await new Promise(r => setTimeout(r, 300));
  await shot(`hover${i + 1}`);
}
console.log(errors.length ? "ERRORS: " + errors.join(" | ") : "no JS errors");
await browser.close();

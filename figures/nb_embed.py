"""Replace static <img> figures in a course notebook by interactive figures (show_figure cells).

Re-running it for an already embedded figure refreshes the pre-rendered output (after a figure was rebuilt).

Usage (from the repo root):
    python figures/nb_embed.py 1_ml/ml.ipynb ai_ml_dl prediction leasing_rv lease_contract:900

Each argument is ``<name>[:<width>]``. The markdown cell that contains ``img/<name>.png`` loses its
``<div><img …></div>`` block; a hidden code cell ``show_figure("<name>", …)`` is inserted right after it
(same slide, input hidden in notebook and slides). The cell output is pre-rendered, so the figure
shows without executing the notebook. Without ``:<width>`` the width of the original ``<img>`` is kept;
a caption other than "Image source: Author" is kept (or replaced via ``CAPTIONS``).

``MERGE`` lists figures that replace several static images in consecutive cells (e.g. the three decision
tree images): their texts are combined into one cell, followed by the single interactive figure.
"""
import ast
import importlib.util
import json
import re
import sys
from pathlib import Path

DEFAULT_CAPTION = "Image source: Author"
# third-party images that were redrawn: credit the source of the content
CAPTIONS = {
    "rv": 'Data source: <a href="https://diminishedvalueofgeorgia.com/the-top-10-slowest-depreciating-used-cars-in-the-u-s/">'
          "Diminished Value of Georgia</a>, figure: Author",
    "lease_contract": 'Adapted from: <a href="https://www.realcartips.com/leasing/0433-sample-lease-contract.shtml">RealCarTips</a>',
    # callables rewrite the original caption (keeps its link) when the figure is first embedded
    "king-analogy-viz": lambda c: c.replace("Image source:", "Idea:") + ", figure: Author",
    "embedding_types": lambda c: c.replace("Image source:", "Adapted from:").replace("Devlin et al.</a>", "Devlin et al. (2019)</a>"),
    "genai_impact": lambda c: c.replace("Image source:", "Data source:") + ", figure: Author",
}
MERGE = {"decision_tree": ["decision_tree_1", "decision_tree_2", "decision_tree_3"]}

nb_path = Path(sys.argv[1]).resolve()
specs = [(a.split(":")[0], int(a.split(":")[1]) if ":" in a else None) for a in sys.argv[2:]]

spec = importlib.util.spec_from_file_location("module_util", nb_path.parent / "util.py")
util = importlib.util.module_from_spec(spec)
spec.loader.exec_module(util)


def render(name: str, width: int, caption: str) -> str:
    captured = []
    import IPython.display as disp
    orig = disp.display
    disp.display = lambda obj: captured.append(obj.data)
    try:
        util.show_figure(name, width=width, caption=caption)
    finally:
        disp.display = orig
    return captured[0]


def block(png: str) -> re.Pattern:
    """<div><img src="img/<png>.png" … width="N"> [<p><small>caption</small></p>] [</div>]"""
    return re.compile(r'\s*<div style="text-align: center;">\s*<img src="img/' + re.escape(png)
                      + r'\.png"[^>]*?width="(\d+)"[^>]*>\s*'
                      + r'(?:<p><small>(.*?)</small></p>)?\s*(?:</div>)?\s*', re.S)


def call(name: str, width: int, caption: str) -> str:
    cap = "" if caption == DEFAULT_CAPTION else f", caption={caption!r}"
    return f'show_figure("{name}", width={width}{cap})'


nb = json.loads(nb_path.read_text(encoding="utf-8"))
cells = nb["cells"]
for name, width_override in specs:
    existing = [c for c in cells if c["cell_type"] == "code" and f'show_figure("{name}"' in "".join(c["source"])]
    if existing:  # already embedded: refresh the call (width/caption) and the pre-rendered output
        for c in existing:
            src = "".join(c["source"])
            width = width_override or int(re.search(r"width=(\d+)", src).group(1))
            m = re.search(r"caption=('(?:[^'\\]|\\.)*'|\"(?:[^\"\\]|\\.)*\")", src)
            fixed = CAPTIONS.get(name) if isinstance(CAPTIONS.get(name), str) else None
            caption = fixed or (ast.literal_eval(m.group(1)) if m else DEFAULT_CAPTION)
            c["source"] = ["from util import show_figure\n", call(name, width, caption)]
            c["outputs"][0]["data"]["text/html"] = render(name, width, caption).splitlines(keepends=True)
        print(f"{name}: output refreshed")
        continue

    pngs = MERGE.get(name, [name])
    idxs = [next(i for i, c in enumerate(cells) if c["cell_type"] == "markdown" and f"img/{p}.png" in "".join(c["source"])) for p in pngs]
    texts, widths, caption = [], [], None
    for p, i in zip(pngs, idxs):
        src = "".join(cells[i]["source"])
        m = block(p).search(src)
        assert m, f"image block for {p} not found"
        widths.append(int(m.group(1)))
        caption = caption or (m.group(2) or "").strip() or None
        texts.append((src[:m.start()] + src[m.end():]).strip())
    width = width_override or max(widths)
    rule = CAPTIONS.get(name)
    caption = (rule(caption or DEFAULT_CAPTION) if callable(rule) else rule) or caption or DEFAULT_CAPTION
    rest = "\n".join(f"{k + 1}. {t}" for k, t in enumerate(texts)) if len(pngs) > 1 else texts[0]

    idx = idxs[0]
    md = cells[idx]
    for i in sorted(idxs[1:], reverse=True):   # merged figures: drop the follow-up cells
        del cells[i]
    code_meta = {"jupyter": {"source_hidden": True}, "slideshow": {"slide_type": "-"}, "tags": ["remove_input"]}
    code = {
        "cell_type": "code", "execution_count": None, "metadata": code_meta,
        "outputs": [{"output_type": "display_data", "metadata": {},
                     "data": {"text/html": render(name, width, caption).splitlines(keepends=True),
                              "text/plain": ["<IPython.core.display.HTML object>"]}}],
        "source": ["from util import show_figure\n", call(name, width, caption)],
    }
    if nb.get("nbformat_minor", 0) >= 5:   # nbformat 4.5+ requires cell ids
        code["id"] = f"fig-{name}"
    if rest:      # keep the text, add the figure below it on the same slide
        md["source"] = rest.splitlines(keepends=True)
        cells.insert(idx + 1, code)
    else:         # the markdown cell only held the image: replace it, keep its slide type
        code["metadata"]["slideshow"] = md.get("metadata", {}).get("slideshow", {"slide_type": "-"})
        cells[idx] = code
    print(f"{name}: cell {idx} ({'text kept' if rest else 'replaced'}), width {width}, caption {caption[:40]!r}")

nb_path.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")

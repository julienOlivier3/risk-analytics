# Interactive course figures

Hand-drawn (Excalidraw-style) SVG figures that replace static PNGs in the course notebooks and slides.

* **Click** on a figure → it is rebuilt step by step (each click = next step); after the last step the
  complete picture is shown again. **↺** shows the complete picture immediately.
* **Hover** over an element → a tooltip explains it.
* Without JavaScript (e.g. `<img src="….svg">`, GitHub, untrusted Jupyter outputs) the SVG shows the
  complete, static picture.

## Files

| File | Purpose |
|---|---|
| `lib.mjs` | Building blocks: rough.js shapes, text, fonts, CSS, the click/hover runtime, `figure()` writer |
| `timeline.mjs` | `aiMlDl({name, outDir, nlp, genai})`: the AI ⊃ ML ⊃ DL timeline, optionally with the NLP band (module 2) and the GenAI box (module 3) |
| `ml.mjs` | Module 1 intro figures: `ai_ml_dl`, `prediction`, `leasing_rv` |
| `ml_data.mjs` | Module 1 data figures: `rv`, `ml_pipelines`, `vin`, `lease_contract`, `one_hot_encoding` |
| `ml_models.mjs` | Module 1 model figures: `decision_tree`, `biasvariance`, `random_forest`, `gradient_boosting`, `cross_validation`, `search` |
| `nlp.mjs` | Module 2 (→ `2_nlp/img/`): `ai_ml_dl_nlp`, `claims_processing`, `linguistic_domains`, `tf`, `tf-idf`, `word_embedding`, `polysemy`, `word2vec`, `word2vec_training`, `word2vec_embedding`, `king-analogy-viz`, `embedding_types`, `attention`, `bert_mlm`, `bert_nsp`, `vectors`, `bertopic2` |
| `genai.mjs` | Module 3 (→ `3_genai/img/`): `ai_ml_dl_nlp_genai`, `genai_impact`, `genai_use_cases`, `llm`, `rag`, `agentic_rag`, `llm_rag_agentic_rag`, `vector_store`, `vector_embeddings` |
| `agentic.mjs` | Module 4 (→ `4_agentic/img/`): `llm_to_agent`, `agent_anatomy`, `architecture`, `mcp_architecture`, `progressive_disclosure`, `ews_graph` |
| `icons.mjs` | Shared icons: small cars, price tags, tree nodes and branches, person, robot, database, globe |
| `fonts/` | Subset fonts embedded into every SVG: Virgil (Excalidraw handwriting) and Nunito Bold, both SIL OFL 1.1 |
| `nb_embed.py` | Replaces the `<img>` of a figure in a notebook by a hidden `show_figure("<name>")` cell, or refreshes its pre-rendered output. Arguments `<name>[:<width>]`; keeps non-default captions (`CAPTIONS` overrides them: a string replaces, a function rewrites the original caption, e.g. "Image source" → "Adapted from"), `MERGE` combines several images into one figure |
| `shoot.mjs`, `test_slides.mjs`, `test_lab.mjs` | Dev checks in headless Chrome (screenshots of every step, slides, JupyterLab) |

## Workflow

```bash
cd figures && npm install                         # once (rough.js + puppeteer-core; uses the local Chrome)
node ml.mjs && node ml_data.mjs && node ml_models.mjs   # build the module 1 SVGs (written to 1_ml/img/)
node nlp.mjs && node genai.mjs && node agentic.mjs     # modules 2–4 (2_nlp/img/, 3_genai/img/, 4_agentic/img/)
node shoot.mjs ../1_ml/img/prediction.svg <outDir> 300,300   # optional: screenshots of all steps + a hover
cd .. && .venv/Scripts/python.exe figures/nb_embed.py 1_ml/ml.ipynb prediction lease_contract:900   # embed, or refresh after a rebuild
# then re-export the slides (command in CLAUDE.md, incl. --TagRemovePreprocessor.remove_input_tags remove_input)
```

## How a figure is shown in a notebook

`util.show_figure(name, width)` (a copy lives in each module's `util.py`) outputs the SVG as a plain `<img>` plus a script that swaps it for the
inline, interactive SVG. Scripts only run in **trusted** outputs: JupyterLab after the cell was executed
(or *File → Trust Notebook*), VS Code, and the exported reveal.js slides. Untrusted notebooks keep the static image.
The code cell is collapsed in the notebook (`source_hidden`) and removed from the slides (tag `remove_input`).

## Animation API (see `lib.mjs`)

`g({ step, anim, tip, style }, ...children)`: `step` = build step, `anim` ∈ `fade | pop | draw | move | grow |
growx | growy | shift | topple | pendulum | fall | spin`, `tip` = tooltip text (`**bold**` supported), `style` = CSS variables such as
`--delay`, `--dur`, `--from`, `--origin`. Never put a `transform` attribute on an animated group – wrap it instead.

Elements with `extra: 'data-until="k"'` (optionally `data-from`) are only visible in steps from…until (e.g. a label that disappears later). Text and fills inside a `draw` group appear once the stroke is drawn.
Module 4's notebook is built from `.venv-agentic/_scripts/nb/*.nbsrc`: figure cells there are `%% code - [remove_input]` cells calling `show_figure`.
Figures not reproduced (kept static): screenshots (`openai3`, `langsmith`), logo banners, third-party diagrams that cannot be redrawn faithfully (`genai_industry` heatmap, `langgraph.svg`), GIFs.
Fragments: `node test_slides.mjs <slides.html> <outDir> <fig…>` reveals the slide's fragments before clicking.

# How Material Studio selects shader guidance

**Option A · Local LLM application · One student · Workflow 10**

> I give the app a texture and describe the result I want. CHORD estimates the starting maps. Qwen examines the image and the request, chooses relevant shader notes and proposes seven editable controls. I can correct the proposal before Blender renders it. The visual modes can inspect the Cycles preview and revise the material up to twice.

## What the model decides

**Qwen3.5 4B makes the final relevance and ordering decisions in B2, B3 and B4.** The previous keyword bonus, material category bonus, similarity threshold and conflict filters are gone. The number next to a note in Lab is its position in Qwen's list. It carries no confidence or similarity score.

Nomic Embed Text still provides semantic search. Its ordering determines which extra notes get a full reading and which example captions fit into the context. The model can make mistakes at both stages. The user can change the category, exclude an example, edit a value or cancel the plan.

| Stage | How it works | Where to inspect it |
|---|---|---|
| Input | CHORD supplies the source maps. The requested finish may be very different from the source. | [extract.py](extract.py) and the editor |
| Retrieval | Nomic embeds the original prompt. FAISS compares normalized vectors against note topics with text and approved example captions with categories. The cache stores document vectors by model and content. | [references.py](references.py), `vector_scores` |
| First model call | Qwen sees the original request, a source thumbnail if available, preset and locks, every note topic, and up to 12 eligible example captions. It describes the desired result, identifies the material and finish, and proposes up to three note IDs and two example IDs. | `retrieve` in the run log |
| Second model call | Qwen reads the complete text of its initial notes plus the first 12 semantic candidates, with duplicates removed. It selects up to three notes. Empty selections are valid. | `select_notes` and `selection.full_text_candidates` |
| Planning | Qwen sees the original prompt, source texture, selected text, compact example settings, CHORD starting values and constraints. It proposes a structured `apply_material` call. | [engine.py](engine.py), `decision` |
| Confirmation | The editor shows the interpretation, proposed values, references and warnings. Changing the category or excluding an example requests a new proposal. | **Review the proposed edit → Shader notes and examples** |
| Visual review | B3 and B4 inspect Cycles previews. B3 keeps the last distinct result. B4 averages Qwen scores across two image orders. Workflow 9 can test an intermediate roughness and asks Qwen to [compare tied finishes](README.md#ai-pipeline) against the prompt. | **Lab → Run details** |

**Single pass** counts material proposals. B2 normally uses three Qwen calls. B1 skips reference selection, while ALL sends all 124 notes in a larger context. The editor renders one comparison after approval in all three modes. That render adds no model tokens. The reference selection calls in B2 are included in `data/token_calls.csv` and the retrieval stage time. Nomic tokens are counted separately.

**B0** since workflow 8 renders the four CHORD maps directly without using the text prompt, Qwen or retrieval. It provides an image-only baseline. The original study used a scripted preset for B0, so those archived results describe a different baseline.

### What remains deterministic

- Every workflow starts with the original CHORD estimates and neutral controls. Each plan uses the same baseline for the same texture, independent of previous suggestions and presets. Explicit locks still constrain the plan. A review within the same run uses the latest rendered candidate.

- B4 can calculate a midpoint for two tied candidates that differ only in roughness. Qwen evaluates the new render with the other two. If the visual comparison remains tied, Lab identifies the fallback. The application no longer chooses based on similarity to the input texture.

- Only approved, enabled examples rated at least 4/5 qualify. Study runs freeze the library and exclude held-out inputs. The editor can exclude an example for a single request. Only the first 180 characters of each candidate caption appear during selection.
- The app checks generated identifiers and prevents duplicates. A malformed reply gets one repair attempt. A failed selector stops planning and reports an error. The app never silently substitutes the top cosine matches.
- [guidance.py](guidance.py) and [engine.py](engine.py) preserve locks, manual edits, recognized numeric targets, supported preservation requests, and valid slider ranges. In RAG modes an inferred brightness or relief label alone cannot move a slider. B4 retains explicit checks when choosing between renders.
- For a mixed finish, Qwen can quote an area fraction from the request and calculate the exposed share. The app checks that the quote occurs in the request and asks for a correction if a uniform proposal conflicts with the model's calculation. The model can still misunderstand the fraction. A textured mask is treated separately. A single uniform slider can approximate the total share but cannot position rust or paint chips.
- The project uses local pretrained weights. No fine-tuning, cloud call or new model download is required if the [existing setup](README.md#setup) is complete.

### The knowledge base

[rules.json](rules.json) grew from 14 to **124** distinct notes. The collection covers bare and coated metals, wear, fabrics and leather, glazing, stone, wood, moisture, light response, detail preservation, numerical edits and the limits of the seven controls. Each note has a stable ID, topic, source and short guidance. These are authored modeling suggestions. Their wording and examples can bias results.

For background on shader controls see the [Blender Principled BSDF reference](https://docs.blender.org/manual/en/4.5/render/shader_nodes/shader/principled.html). The [Adobe PBR Guide](https://www.adobe.com/learn/substance-3d-designer/web/the-pbr-guide-part-2) discusses metallic surfaces and coverage. The guide in this project adapts these concepts to the editor's available controls.

## Measuring request matching

The results below were recorded with workflow 5. Workflow 6 changed B4 render selection. Workflow 7 adds a text-only check for editable metal finishes in B4 and verifies candidate IDs and metalness across two scoring orders. The text retrieval and B2 checks below do not measure the quality of B4 visual judgments.

Three agents defined separate tests and ran the local models. The prompts and acceptance criteria were fixed before their first runs. Those runs exposed errors in rejected finishes, partial coverage and preservation. We used these findings during development, then repeated the same checks. **The final figures are regression checks.** They do not estimate generalization, human preference, or how accurately a finished render resembles a reference photograph.

[Cases and acceptance criteria](intent_cases.json) · [Final per-case results](results/intent_v5.json) · [Test runner](check_intent.py)

| Suite | First run | Final run | What was scored |
|---|---:|---:|---|
| I · Text retrieval | 10/12 | **12/12** | An allowed note was present and no forbidden note appeared. |
| M · Material transformations | 7/10 | **10/10** | Every requested control passed its tolerance after validation. |
| C · Constraints and preservation | 9/10 | **9/10** | Every checked value, relative edit and lock in a request passed. |

In the final I run an allowed note also ranked first for all 12 requests. All eight explicit category checks passed. In the first run two selections included a finish the user wanted to replace or avoid.

| First material proposals | Raw Qwen targets met | Applied targets met | Applied requests meeting all targets |
|---|---:|---:|---:|
| Material transformations | 25/25 | 25/25 | 10/10 |
| Constraints and preservation | 31/34 | 33/34 | 9/10 |
| Both image suites | **56/59** | **58/59** | **19/20** |

- For 70% paint coverage and one quarter of steel visible, the first version kept the source metalness of 0.97 in both cases. The final model proposed 0.30 and 0.25. These tests use a uniform map.
- A metalness lock and an exact relative roughness target corrected two raw proposals. The remaining failure was C06. Qwen chose the correct porcelain note but used roughness 0.824 for a smooth glaze. The specified test interval was 0 to 0.30. The model had interpreted the target as matte.
- In this batch, median total Qwen usage was 2,626.5 tokens for text selection and 4,070 for an image-based B2 proposal including selection. These are measurements of this prompt set.

**Eight fresh requests.** After the changes were frozen, [eight new prompts](fresh_cases.json) were run on the same three sample textures. No changes were made to the selector or planner based on their results. [The per-case report](results/fresh_v5.json) records **5/8** fully matched requests and **24/28** checked controls, both raw and applied. These prompts are new, but the textures are familiar. This smaller test gives a more cautious picture of how the system handles unfamiliar phrasing.

| Miss | Expected | Observed |
|---|---|---|
| F01 · Unvarnished brass | Moderately rough bare brass without a clear layer | No note selected. Metalness reached 0.92, but roughness reached 0.85 and the old 0.40 coat remained. |
| F05 · Change only the transparent top layer | Set its strength to 65% | Qwen interpreted this as reducing gloss. The resulting coat weight was 0.26. |
| F07 · 20% more roughness | 0.36 × 1.2 = 0.432 | The proposal rounded to 0.43. This fails the exact numeric criterion. |

When a setting is critical, check the displayed interpretation and enter the value directly before applying the proposal.

**Original 14 prompts.** The [older selector](results/retrieval_check.json) returned the expected ID first in 12/14 cases and within three in 14/14. The [current run](results/retrieval_v5.json) returned the exact ID first and within three in **10/14**. The original expected IDs were kept unchanged. The new guide offered `damp-pavement`, `edge-stitch` and `hard-plastic` instead of the more general original IDs. The clear-coat question produced no note. All four count as misses. A larger catalog creates competing valid answers and does not guarantee higher retrieval accuracy.

The I cases use prompts only with a neutral starting surface. A pass requires at least one allowed ID and no explicitly forbidden ID. Category is reported separately. The M, C and F cases use the bundled nickel, marble and leather textures with their cached CHORD maps, uniform metalness and no saved examples. They measure B2 proposals before visual review. Each request must pass all of its specified targets. Numeric ranges are engineering tolerances. A pass can still include an undesired change to an unscored control.

The raw columns use the final valid Qwen tool reply before locks and numeric enforcement. The applied columns use the proposal after those checks. Seeds are stored alongside the requests. Evaluations used warm local models between cases. Token counts include any retries. Embedding cache state can affect token totals. Elapsed time in this batch should not be used as an interactive latency benchmark.

### Reproduce the checks

Run from the application directory with Ollama available and the editor idle. The commands use local inference and the bundled assets. No user project or personal example enters the tests.

```powershell
& .\.venv\Scripts\python.exe -B -X utf8 check_intent.py --output data/intent_repeat.json
& .\.venv\Scripts\python.exe -B -X utf8 check_intent.py --fresh --output data/fresh_repeat.json
& .\.venv\Scripts\python.exe -B -X utf8 check_retrieval.py --output data/retrieval_repeat.json
& .\.venv\Scripts\python.exe -B -m unittest -v
```

### End-to-end check

A separate smoke test used isolated copies of the bundled samples and the normal model lifecycle.

| Mode | Observation | Qwen calls | Qwen tokens |
|---|---|---:|---:|
| B2 | A steel door with two fifths exposed produced 0.40 metalness. The selection needed one repair. | 4 | 5,623 |
| ALL | The full 124-note guide fit in the larger context. Qwen proposed matte leather after one repair. | 2 | 10,842 |
| B4 | For a dry satin marble request, Blender Cycles rendered two different proposals. Qwen reviewed both and compared the passes. The app kept the first. | 6 | 8,562 |

The call totals match the exported CSV and include retries. These three requests use different inputs, so the numbers do not establish a cost or quality ranking.

### Earlier evaluations

The [80-trial study](results/study.md) used workflow 3, eight inputs, five workflows and two repetitions. The frozen library had 14 shader notes and zero approved examples. All 80 scenes reopened. The earlier study compared timing, memory, tokens, revisions and export integrity. It predates both the new retrieval calls and B4 tie checks. The [trial table](results/trials.csv) is historical. A new matched study and independent human ratings are needed to compare visual quality with the updated approach. The Phase 1 proposal also called for mean absolute error against synthetic materials with known parameters. That comparison remains open.

### Archived steel wall example from the previous selector

The following record explains older Lab logs. The weighted ranking in this example was retired in version 5.

This example predates workflow 10. The request was “make it look like wall from the steel”. The source image was a dark, worn surface. The editor started at metalness 0.51 and roughness 0.28. CHORD's original metalness map was uniformly black. A new run on this texture now starts at CHORD's estimated metalness of 0.00.

1. [guidance.py](guidance.py) identified steel as the desired material. The prompt gave no numerical target, so metalness stayed open.
2. [references.py](references.py) searched the local library. The `unpainted-metal` note scored **0.8851**. The text similarity was 0.8085, the finish matched and the category matched. Filters left only that note in this case. This score ranks relevance. It is neither metalness nor a probability.
3. [engine.py](engine.py) supplied the note, the original image, source map statistics and starting values to Qwen. The first reply said the surface was mixed but proposed 1.00 across a flat map. A consistency check asked for another judgment. The second reply selected **0.60 metalness and 0.37 roughness** based on visible wear. The code assigned no replacement number.
4. Blender rendered a sphere with those settings. Qwen reviewed the image and kept the values. This run used a single rendered pass. The pre-render retry and the post-render review are different operations.

#### Earlier proposals on the same input

These are observed proposals on the same image and starting controls. Each row came from a local model call. The examples are development checks and do not define a preset table.

| Requested finish | Proposed metalness | Proposed roughness |
|---|---:|---:|
| Opaque paint covering the steel | 0.00 | 0.37 |
| Chipped paint with about one-third of the steel exposed | 0.35 | 0.28 |
| Worn steel with a thin grime layer | 0.50 | 0.37 |
| Original steel wall request | 0.60 | 0.37 |
| Clean, bare polished steel | 1.00 | 0.15 |

The estimate can change with the image. The same steel wall prompt on the bundled brushed alloy sample produced metalness 1.00 with that sample's starting settings. A bare conductor can legitimately use 1.00. The [Adobe PBR Guide, part 2](https://www.adobe.com/learn/substance-3d-designer/web/the-pbr-guide-part-2) explains how raw metal, rust and surface deposits affect metallic maps. Roughness controls the spread of the reflection.

**Limit of the slider.** On a flat map, 0.60 gives the whole surface the same intermediate response. It does not locate individual paint chips or prove that 60% of the wall is metal. Preserve a spatial CHORD mask when available, or import a mask to target particular regions. The app adjusts shader controls and cannot paint a new pattern from a text prompt. Explicit targets, locks and manual confirmation edits have priority.

## Short demonstration

1. Open Brushed alloy and choose **RAG single pass**. Ask for chipped paint with 70% coverage.
2. Expand the references. Explain the requested end state, which note Qwen selected first, and how much exposed metal the proposal represents. Inspect the editable slider values.
3. Cancel and repeat in **Qwen single pass** to compare a proposal without retrieval on the same input.
4. Choose **Best visual result** and approve a plan. In **Lab → Run details**, inspect the goal, selected notes, constraints, token use and rendered passes. Explain that measuring a specific slider request and judging an image's appearance answer different questions.

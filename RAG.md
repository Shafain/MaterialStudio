# How Material Studio uses retrieval

**Option A · LLM application · One student**

> I give the app a texture and describe the surface I want. Ubisoft CHORD estimates the starting maps. A local search retrieves relevant shader notes. Qwen sees those notes, the image and my request, then proposes seven editable Blender controls. After I approve them, the visual workflow checks a Cycles render and can revise the material twice. I compare the same model with retrieval off and on to see what that step adds.

## One request from input to decision

The request was “make it look like wall from the steel”. The source image was a dark, worn surface. The editor started at metalness 0.51 and roughness 0.28. CHORD's original metalness map was uniformly black. Its estimated metalness was 0.00. Those numbers answer different questions. One describes the current edit and the other describes the original estimate.

1. [guidance.py](guidance.py) identified steel as the desired material. The prompt gave no numerical target, so metalness stayed open.
2. [references.py](references.py) searched the local library. The `unpainted-metal` note scored **0.8851**. The text similarity was 0.8085, the finish matched and the category matched. Filters left only that note in this case. This score ranks relevance. It is neither metalness nor a probability.
3. [engine.py](engine.py) supplied the note, the original image, source map statistics and starting values to Qwen. The first reply said the surface was mixed but proposed 1.00 across a flat map. A consistency check asked for another judgment. The second reply selected **0.60 metalness and 0.37 roughness** based on visible wear. The code assigned no replacement number.
4. Blender rendered a sphere with those settings. Qwen reviewed the image and kept the values. This run used a single rendered pass. The pre-render retry and the post-render review are different operations.

### What changed with the request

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

## What counts as RAG in this project

Retrieval-augmented generation (RAG) means the application searches a separate knowledge source at request time and gives the selected evidence to the model before it generates an answer.

| Step | Actual implementation |
|---|---|
| Knowledge | [rules.json](rules.json) contains 14 short, curated shader notes. They summarize guidance from the Adobe PBR Guide, Blender's Principled BSDF and project presets. These are locally written notes. The app does not search entire manuals or the web. |
| Optional examples | **Lab → Examples** stores approved edits. Only enabled examples rated 4 or 5 out of 5 qualify. A fresh installation starts with none. The project still retrieves notes when the library is empty. |
| Query | The English prompt, material category and any recognized metal finish form a text query. One note is one document. Each eligible example uses its category and caption as text. |
| Embeddings | [advisor.py](advisor.py) calls local Ollama with `nomic-embed-text:latest`. Texts use the Nomic search query and document prefixes. Document vectors are cached by content and model digest. Each new request embeds its query. |
| Search | [references.py](references.py) normalizes the vectors and builds an in-memory FAISS CPU `IndexFlatIP`. Its inner products give cosine similarity. Searching all candidates is inexpensive for this small collection. |
| Filtering and ranking | The app removes conflicts, checks the category and uses a weighted score. A recognized metal request requires a matching finish cue. The search can return fewer than the maximum. |
| Generation | [engine.py](engine.py) adds up to **three shader notes** and **two approved examples** to Qwen's context. Examples provide captions, settings, modes, ratings and input estimates. Their saved images stay in the library. Qwen sees the current input image directly. |
| Execution and review | `qwen3.5:4b` returns a structured instruction. Pydantic checks the arguments and Python enforces locks and explicit requests. Blender renders the material. Visual review reuses the selected references and adds the current render. Changing the category or excluding examples before applying runs retrieval again. |

**Ranking details.** A note earns 60% from cosine similarity, 25% for a matching intent and 15% for a matching material category. When neither cue nor category matches, similarity must reach 0.75. Examples use 50% text similarity, 15% category, 15% shared cues or keywords, 10% proximity of CHORD roughness and metalness means, and 10% normalized user rating. Candidates must satisfy the semantic and overlap checks and reach a total example score of at least 0.60.

CHORD map prediction, numeric validation, Blender rendering and visual feedback are distinct from retrieval. The app uses the existing model weights. Approving a new example changes what future searches can find without training or fine-tuning.

## Does this satisfy Option A?

The course brief asks for an application, a technical approach, objective metrics, application quality metrics and an evaluation pipeline. This project addresses each part. The brief lists RAG among possible techniques. The technical choices and study design below are the project's implementation choices.

| Requirement | What to show |
|---|---|
| Application | Import a texture, describe a finish, review or edit the plan, view the result and export maps plus a packed Blender scene. |
| LLM contribution | Show Qwen's proposed tool call, its explanation and any revisions. CHORD supplies the initial maps. Nomic and FAISS supply relevant evidence. |
| Objective metrics | Report per-stage and total time, device-wide peak VRAM, Qwen input and output tokens, Nomic input tokens, failure counts and usable exports. Local execution incurs no paid inference API fee. Electricity and hardware costs were not measured. |
| Application metrics | Separate note retrieval success from render quality. Use blinded 1–5 scores for request match, physical realism and detail preservation. A technically valid export alone cannot establish quality. |
| Evaluation pipeline | Compare the same inputs and seeds across workflows. Freeze the reference library, record the selected notes and parameters, verify the outputs, then have reviewers rate anonymized renders. |

### What the measurements support

**Current retrieval check.** [check_retrieval.py](check_retrieval.py) defines 14 labeled development prompts with one expected note each. It runs the actual Nomic and FAISS pipeline with the example library excluded. Initially, 11 expected notes ranked first and 13 appeared in the first three. The phrase “too shiny” caused a missed matte request. After correcting the intent parser and filtering weak matches, **12/14 ranked first** and **14/14 appeared within three**. [The current results](results/retrieval_check.json) include every query, expected ID, returned IDs and rank. These prompts helped develop the system. They do not measure generalization to unseen users or visual improvement.

To run the check from the project folder with the local models installed, finish or cancel any active suggestion first. Then run the following in PowerShell.

```powershell
.\.venv\Scripts\python.exe -B -X utf8 check_retrieval.py
```

**Earlier 80-trial study.** The [study report](results/study.md) and [trial data](results/trials.csv) cover eight held-out texture requests, five workflows and two seeds. The study used CHORD example textures and a frozen set of 14 notes with zero approved examples. It predates the new metal checks. Its figures apply to that earlier version.

| Code | Role | Median total seconds | Valid exports |
|---|---|---:|---:|
| B0 | Scripted preset without an LLM | 38.2 | 16/16 |
| B1 | Qwen single pass without retrieval | 50.6 | 16/16 |
| B2 | Qwen single pass with retrieval | 57.3 | 16/16 |
| B3 | Retrieval and visual feedback, keep the last pass | 92.3 | 16/16 |
| B4 | Retrieval and visual feedback, select among distinct renders | 107.8 | 16/16 |

**B1 versus B2 isolates adding the retrieved notes.** Across 16 pairs matched by input and seed, the median extra time was 7.00 seconds and the median extra Qwen usage was 156 tokens. All 80 scenes reopened in Blender. There were no recorded schema or out-of-memory failures in those 80 counted trials. One interrupted attempt was archived separately. The study does not measure the effect of approved examples.

The initial proposal outlined three conditions and 48 runs. The implementation separates retrieval, review and pass selection into five conditions and 80 runs. Use the table above for current method names. The optional **All shader notes** mode sends the whole guide without a search. Comparing that mode with B2 would test whether selecting a few notes helps more than providing every note.

**Work still open from Phase 1.** The proposal included three independent reviewers and a mean absolute error comparison against known synthetic material parameters. Neither result is in the current course snapshot. Collect independent ratings in **Lab → Study → Blind review** and use known reference materials for parameter error before claiming a quality gain. A new benchmark would be needed to attribute such a gain to this version of the editor.

## A short live demonstration

1. Choose **RAG single pass**, enter a request and open **Shader notes and examples** in the proposal. Show the note text, source and match score.
2. Cancel without applying so the starting material stays identical. Try **Qwen single pass** with the same image and request. It receives no retrieved notes.
3. Choose **Best visual result**, submit the same request and approve the plan. Open **Lab → Run details** to compare the initial settings, AI plan and result. Inspect the notes, source statistics, timing, token use and any corrections.
4. If asked whether RAG helped, distinguish the observed search result and extra processing time from the pending human assessment. Keep the same texture, prompt, geometry and lighting when comparing images.

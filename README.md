# Material Studio

**A desktop editor that uses a local large language model (LLM) to create physically based rendering (PBR) materials**

**University project · Option A · Design and implement an LLM application · One student**

Read the **[Material Studio guide](https://materlia-studio-guideline.netlify.app)** to learn how the project works, from importing a texture to reviewing the result in Blender.

Material Studio turns a single color texture into an editable material. The user can move sliders, describe a finish in English, or combine both. The app estimates how the surface should respond to light, proposes settings, renders the result in Blender, and can revise the material after looking at the render. The user has the final say and can export the texture maps, settings, and an editable Blender comparison scene.

> **Handoff for a new reader or AI assistant**
>
> This is a working Windows application. The active project is `MaterialStudioDesktop`. Start with [app.py](app.py), [engine.py](engine.py), and [ui/studio.js](ui/studio.js). The working default is **B4 · Best visual result**. The next evaluation task is independent blind review of existing renders. No new training or benchmark run is needed to inspect the completed work.

| Project status | What has been verified |
|---|---|
| Local inference | Ubisoft CHORD, Qwen3.5 4B, and Nomic Embed Text run on the laptop. Model weights stay fixed. |
| Rendering | A fast editor preview, interactive Cycles updates, and editable Blender exports work on the RTX 4060 Laptop GPU. |
| Engineering checks | Automated tests cover retrieval, tool validation, render identity, B4 ranking and ties, token accounting and other behavior. [Model checks](RAG.md#measuring-request-matching) use the actual local models. |
| Completed study | 8 inputs × 5 workflows × 2 repetitions. All 80 scenes reopened in Blender and all 400 exported maps passed file checks. |
| Open question | Which workflow produces the most convincing material for a person viewing it? No independent human scores have been collected in this snapshot. |

**Sharing the project**

This README contains the project history, design, measured results, and remaining work. Send `MaterialStudioDesktop.zip` with it when the recipient needs to inspect or change code. The links below resolve inside that folder. A copy of this document alone cannot run the application or supply the private render files.

[Demonstration](#demonstration) · [Setup](#setup) · [Editor](#editor) · [AI pipeline](#ai-pipeline) · [Rendering](#rendering) · [Lab](#lab) · [Study results](#study-results) · [Reproduction](#reproduction) · [Code guide](#code-guide) · [Continuing the project](#continuing-the-project)

## Project history and scope

The original idea came from *Batman: Arkham City*. The question was whether a local AI system could update legacy textures so that light interacts with the surfaces more realistically. Early local experiments explored stone, metal, a cloak, and a separate Blender suit-and-cape comparison. They helped establish why a flat before/after screenshot was insufficient for judging roughness and reflections.

The course deliverable became a reusable material editor. It accepts a color image and works on a sphere, plane, or cube. The university package uses original sample textures. The earlier game studies, proprietary assets, game archive handling, and old prototypes are outside this application. It does not install a game modification, import an arbitrary character mesh, replace engine shaders, or add ray tracing to a running game. **The ray tracing happens in Blender Cycles.**

The project qualifies as **Option A** because the main deliverable is a usable LLM application. The controlled experiment evaluates that application. The workflow combines pretrained models, retrieval, constrained material operations, and feedback from rendered images. CHORD and Qwen use their pretrained weights.

### Decisions made during development

| Decision | Reason and consequence |
|---|---|
| Keep inference local | The target machine has an NVIDIA GeForce RTX 4060 Laptop GPU with about 8 GB VRAM. Runtime evaluation emphasizes seconds, memory, tokens, failures, and material quality. |
| Use a specialist vision model and a separate language model | CHORD estimates spatial texture maps. Qwen turns the request and image evidence into seven editable controls. Each contribution can be inspected separately. |
| Remove fine-tuning | Training scripts and the training UI were removed. Approved examples are retrieved at request time. A small example library can be inspected, corrected, or disabled without changing weights. |
| Keep manual editing available | Users can work without a prompt, lock important properties, correct the proposed plan, restore a previous pass, and undo edits. |
| Use matched Blender views | Comparing the same object under the same camera and lights makes changes in reflection and surface detail easier to judge. |
| Use the same starting material | All workflows start from CHORD. The editor reuses cached maps. Study trials use fresh estimates, frozen references, and no manual corrections. |

## Demonstration

On the configured laptop, open `start.cmd` or open this folder in VS Code and press **Ctrl+Shift+B**. A clean installation starts with **Verde marble**. An existing installation reopens the most recent project.

1. In **Projects**, choose **Verde marble**. In **Editor**, choose **Split** and drag the divider. Move **Light**. Switch between Sphere, Plane, and Cube.
2. On the original sample preset, raise **Roughness** from 0.18 to 0.75. The reflection becomes broader. Set **Metalness** to 0 and lock it.
3. Turn on **Live Cycles**. Wait for the OptiX timing and inspect the highlight at **Zoom 2×**. Turn it off to return to the immediate preview.
4. Open **Chestnut leather**. Enter *Make the leather matte, not metallic. Set roughness to 75%.* Choose **Best visual result** and click **Suggest with AI**.
5. Check that the plan recognizes leather, proposes roughness 0.75, and respects metalness 0. Change roughness to 0.73 to demonstrate a manual override. Click **Apply and review**. The review should preserve 0.73.
6. In **Lab → Run details**, compare **CHORD start**, **AI plan**, and **Result**. Open a pass to inspect its settings. Look at the retrieved notes, corrections, and measured token counts.
7. Choose **Export → Generate export → Open in Blender**. Switch between **Original**, **Both**, and **Edited**. Orbit the object to see the reflections move.
8. In **Lab → Study**, compare workflow timing and token use. The supplied results can be viewed immediately. **Start study** launches a new experiment.

For a demonstration with no model calls, use the three included samples and their cached estimates. The [bundled Blender scene](demo/material.blend), [settings](demo/settings.json), and [comparison image](demo/comparison.png) show a manual marble preset. This image is separate from the 80 study trials.

![The original marble texture and an edited PBR surface under matched Cycles lighting](demo/comparison.png)

## Setup

### What each feature needs

| Feature | Requirements |
|---|---|
| Read the report, open the CSV, inspect the source | The extracted ZIP. Start with [results/study.md](results/study.md). |
| Run the desktop app, edit samples, inspect the dashboard, export sample maps and settings | Windows, the desktop Python environment, and the bundled assets |
| Open the supplied `.blend` directly | Blender. Use **Z → Rendered** or **F12**. |
| Estimate maps for a new input image | A separate local CHORD checkout, its CUDA Python environment, and cached model files |
| Ask for B1 or ALL suggestions on a prepared texture | Ollama and `qwen3.5:4b` |
| Choose relevant shader notes or examples | Ollama with `qwen3.5:4b`, `nomic-embed-text:latest` and the desktop FAISS dependency |
| Render a comparison in any workflow, use Live Cycles, render a new reference, or create a new Blender scene | Blender with an NVIDIA OptiX device |
| Reproduce the full study | All components above and the eight files referenced by [tasks.json](tasks.json) in the CHORD examples directory |

### Desktop environment

1. Extract the ZIP into a writable folder. Open the folder that contains `app.py`, `setup.cmd`, and `requirements.txt`. Use this folder as the working directory for the commands below.
2. Install [uv](https://docs.astral.sh/uv/) if necessary. Run `setup.cmd` once. It creates `.venv` with Python 3.12 and installs the pinned [desktop dependencies](requirements.txt). The desktop environment includes PySide6, Pydantic, Pillow, NumPy, OpenCV, FAISS CPU, and NVML bindings.
3. Double-click `start.cmd`. The equivalent direct PowerShell command is below.

```powershell
& .\.venv\Scripts\python.exe -B app.py
```

VS Code also includes an [application launch configuration](.vscode/launch.json) and a [default build task](.vscode/tasks.json). Opening `ui/index.html` in a regular browser will not initialize the Qt bridge.

### Local models and Blender

**Ollama**

Install [Ollama](https://ollama.com/) and make these model tags available locally. Initial downloads need internet access. The client uses `http://127.0.0.1:11434/api/`. If the service is offline, the client looks for the `ollama` executable on the system path and tries to start it.

```powershell
ollama pull qwen3.5:4b
ollama pull nomic-embed-text:latest
ollama list
```

**Blender**

The study used Blender **5.2.0 LTS** with Cycles OptiX. The app checks `BLENDER_EXE`, the system path, then Blender Foundation installation directories. A Blender executable is required for background rendering.

**CHORD**

Set up [Ubisoft La Forge CHORD](https://github.com/ubisoft/ubisoft-laforge-chord) separately, following its access and installation instructions. Its own `.venv\Scripts\python.exe` must be able to import CHORD and CUDA-enabled PyTorch. Make sure the [CHORD weights](https://huggingface.co/Ubisoft/ubisoft-laforge-chord) including `chord_v1.safetensors` and the [Stable Diffusion 2.1 base snapshot](https://huggingface.co/sd2-community/stable-diffusion-2-1-base) are available in the same user's local Hugging Face cache. Run the upstream example first. The Studio worker explicitly loads cached files offline. The desktop setup script only installs the desktop dependencies.

If discovery fails, set the following variables in PowerShell. Replace the example paths with the actual installations and launch from that same window.

```powershell
$env:CHORD_REPO = 'D:\Models\ubisoft-laforge-chord'
$env:BLENDER_EXE = 'C:\Program Files\Blender Foundation\Blender 5.2\blender.exe'
& "$env:CHORD_REPO\.venv\Scripts\python.exe" -c "import os, sys; sys.path.insert(0, os.environ['CHORD_REPO']); import torch, chord; print(torch.cuda.is_available())"
& "$env:BLENDER_EXE" --version
& .\.venv\Scripts\python.exe -B app.py
```

The app also checks for a directory named `ubisoft-laforge-chord` under the application root and the user's Documents or OneDrive Documents directories. Keep the two Python environments separate. Blender runs its own embedded Python for scene work.

## Editor

### Input and controls

Use **Upload** or **Projects → New from texture**. Choose a reasonably flat color image of the surface. A photograph with strong shadows or painted reflections can make the separation of lighting and material properties ambiguous.

- Accepted extensions are `.png`, `.jpg`, `.jpeg`, `.bmp`, `.webp`, `.tif`, and `.tiff`. Each side must be at least 64 pixels, with at most 36 million pixels total.
- Studio keeps a copy of the original. It applies EXIF orientation, converts a working copy to RGB, and limits its long edge to 2048 pixels. The working image drops alpha.
- The prepared image hash identifies cached estimates. A fresh import generates maps once. Cancelling the file picker leaves the project unchanged. If estimation fails, use **Generate maps** on the saved draft.
- **Presets** applies values to the current image. **Projects** opens a different source and its history. The eight presets cover marble, leather, nickel, walnut, fabric, steel, concrete, and plastic. Verde marble, Chestnut leather, and Brushed alloy are fully prepared sample projects.

The table follows the order used by the Python `Surface` model, project history arrays, the JavaScript sliders, and the plan dialog. Keep these definitions synchronized when changing controls.

| UI control | JSON field | Range | Effect |
|---|---|---:|---|
| Roughness | `roughness` | 0–1 | Higher values broaden reflected highlights. |
| Metalness | `metalness` | 0–1 | Usually 0 for stone, leather, or fabric and 1 for exposed metal. |
| Normal strength | `normal_strength` | 0–1.5 | Scales fine surface orientation and renormalizes the vectors. |
| Brightness | `color_gain` | 0.55–1.35 | Multiplies base color in linear light. A value of 1 keeps the estimate. |
| Height | `height` | 0–1 | Controls Blender bump strength using the relative height map. |
| Clear coat | `coat_weight` | 0–1 | Adds a reflective surface layer. |
| Coat roughness | `coat_roughness` | 0.05–0.60 | Controls the width of the top layer's highlight. |

**Map modes.** In **Advanced**, uniform roughness or metalness sets one value across the surface. Preserving detail shifts the original map by the difference between its mean and the target. The result is clipped to 0–1, so the actual mean can differ from the requested value. On a custom metalness mask, white applies the slider, black retains the estimate, and gray blends the two.

**History.** The editor autosaves locally. Use **Ctrl+Z**, **Ctrl+Y**, or **History**. Up to 60 parameter versions are kept, including the starting version. Editing from an older version replaces the redo branch. Light, shape, locks, map modes, and mask are project-wide. Lock icons protect a setting from presets, AI suggestions, and restored passes. The user can still move its slider.

**Plan approval.** The prompt is optional for manual work and unused by CHORD only. When you ask the AI, the editor displays the material type, recognized finish, current and proposed controls, warnings, and retrieved sources. Change the material category or deselect an irrelevant example and choose **Update suggestion**. This requests a fresh plan and resets unsaved number edits in that plan. Deselecting a reference here affects only this request. Edit numbers after replanning. **Apply and render** or **Apply and review** accepts the plan. **Cancel** leaves the material unchanged and preserves the recorded inference cost. **Restore suggestion** returns to the accepted AI result after later slider edits.

## AI pipeline

The system combines **pretrained inference, retrieval-augmented generation (RAG), structured tool use, deterministic validation, and optional visual feedback**. There is no fine-tuning, LoRA adapter, model-weight update, cloud LLM dependency, or Model Context Protocol (MCP) server in the current design. The user-facing application coordinates the tools directly through Python and Qt.

```text
Color texture → prepared RGB → cached maps or CHORD inference → derive relative height
                                      │
                ┌─────────────────────┴─────────────────────┐
                ↓                                           ↓
         Manual editing                              AI-assisted edit
       sliders and presets                       request + locks + image
                │                                  optional retrieval
                │                                Qwen → validated plan
                │                                user approval in editor
                │                               optional Cycles review
                │                                  up to 2 revisions
                │                                   select one pass
                └─────────────────────┬─────────────────────┘
                                      ↓
                          editable history → export
                                      ↓
                    PNG maps + settings + Blender scene
```

### 1. Estimate the material

[extract.py](extract.py) runs **Ubisoft CHORD** in a separate CUDA process. It resizes the working input to 1024 × 1024 for inference, checks the outputs for finite values, and resizes the predictions back to the working image dimensions. CHORD produces **base color, tangent-space normal, roughness, and metalness**. Its output statistics are saved in `chord.json`.

[materials.py](materials.py) derives a fifth map by integrating the slopes encoded in the normal field using a periodic least-squares Fourier method. This estimates relative relief. It does not recover real-world depth. [projects.py](projects.py) computes height from the original normal estimate before applying the Normal strength slider, so setting Normal strength to zero leaves the bump information available.

### 2. Interpret the request

In B2, B3 and B4, Qwen reads the request and input image, identifies the intended material and finish, and summarizes the goal. [guidance.py](guidance.py) checks exact values, common preservation phrases and slider limits. It measures relative targets against the original controls throughout the run. B1 and ALL keep a simpler parser for comparison. The editor also accepts an explicit category correction.

| Example from a starting roughness of 0.38 | Interpretation |
|---|---|
| “Increase roughness by 20%” | 0.456 |
| “Roughness 20% lower” | 0.304 |
| “Set roughness to 20%” | 0.20 |
| “Make it look like a wall made from steel” | Ask Qwen to estimate how much steel is exposed and choose metalness separately from roughness. |
| “Make the leather matte, not metallic” | Keep Leather as the category and constrain metalness to zero. |
| “Don't remove the clear coat” | Preserve the starting coat weight. |

CHORD estimates the original surface. A material name such as steel describes the target and leaves the slider open. For a metal request, Qwen also sees the 10th, 50th and 90th percentiles of base color luminance, roughness and metalness, along with the map mode. It classifies the requested surface as bare, mixed or covered and explains its choice. Explicit numeric targets, preserved values, locks and edits in the confirmation dialog take priority.

In B4, when Qwen identifies the target family as Metal and the metalness control is open, a separate text-only call checks the requested finish. Qwen quotes the words supporting exposed, opaque-covered or partly covered metal. The program verifies the quote occurs in the request. The plan and reviews reuse this interpretation. If the finish is unspecified, the original interpretation remains available. A matching quote alone cannot prove that the model understood it correctly.

The app checks for conflicting choices. For example, a uniform fully metallic map cannot express a partly exposed wall. The app asks Qwen to reconsider once and records the reason, the rejected reply and both calls' tokens. If the second response still conflicts, planning stops or review keeps the validated render. **Lab → Run details → How the model judged metalness** shows the evidence. A flat map can only approximate mixed coverage with one value. Use an imported mask for spatial control.

The sliders display rounded values. The English parser is heuristic. Use an explicit target or lock for a critical value. A conflicting lock wins and triggers a warning. Some finish cues are **soft checks** for comparing renders. For example, the matte check looks for roughness of at least 0.55 and coat weight of at most 0.20.

### 3. Retrieve relevant context

Read the [RAG walkthrough and evaluation](RAG.md) for the complete decision process, example cases, measured results and commands to repeat the checks.

Workflow 5 removes keyword and material-category weights from reference selection. [references.py](references.py) embeds the unmodified request with **Nomic Embed Text**. FAISS orders the topics by cosine similarity. Qwen sees every topic, including the last one. Only Qwen chooses and ranks which references reach the planner.

- **Shader notes.** [rules.json](rules.json) contains 124 notes. Qwen reads the topic catalog, proposes up to three notes and then examines their complete text alongside the first 12 semantic matches. It can keep, replace, reorder or reject them. The final plan receives at most three notes. There is no required minimum or numeric relevance threshold.
- **Approved examples.** The local library requires explicit approval, an enabled entry and a rating of at least 4/5. Among up to 12 nearby captions, Qwen can select up to two examples. The study excludes held-out sources and freezes the library. No category filter or hand-weighted ranking chooses the winners.
- **What the planner sees.** The original request takes priority over the model summary. The input includes current settings, the texture, constraints, chosen note text and compact example metadata. A visual review adds the current Cycles preview. Example images remain in the library. In Lab, **Qwen #1** indicates selection order. Older runs may display their original match score.

The two selection calls appear as `retrieve` and `select_notes` in `data/token_calls.csv`. They count toward total Qwen usage and the retrieval stage time. The usual B2 run now takes three Qwen calls including the material plan. Repairs and user-requested replans add calls. A malformed selection gets one repair attempt. If it still fails, the app reports an error. It never silently substitutes an embedding ranking.

### 4. Plan and apply a material operation

[advisor.py](advisor.py) communicates with local Ollama. [engine.py](engine.py) sends the texture, request, current and starting controls, CHORD averages, locked values, map modes, ranges, and available context to **Qwen3.5 4B**. The default context holds 6,144 tokens. ALL uses 12,288 for the expanded guide. Both use temperature 0.12, a 380-token generation limit and structured JSON output.

The following is an **illustrative response**, included to document the interface. It is separate from the study records.

```json
{
  "tool": "apply_material",
  "observation": "The leather grain is visible. A rougher finish should soften the highlight.",
  "material": {
    "roughness": 0.75,
    "metalness": 0.0,
    "normal_strength": 1.1,
    "color_gain": 1.0,
    "height": 0.32,
    "coat_weight": 0.0,
    "coat_roughness": 0.27
  }
}
```

The first operation must be `apply_material`. During review Qwen may return `accept_preview`. For adaptive metal edits the reply includes a separate `coverage` field. All seven control values are absolute. Pydantic validates the response schema and physical control ranges. A malformed response gets one repair attempt. Python reapplies locks and the recognized constraints, records any adjustment, and executes the supported operation. The application runs its own fixed operations and never executes model-generated code.

In the editor, accepted manual overrides become fixed constraints for later passes. The run stores the automatic proposal, manual changes, and final values separately. Time spent waiting for the person to answer the plan is excluded from the measured job time. Study trials use the automatic plan without a person intervening.

### 5. Review and select a render

The visual workflows render the first validated proposal using Blender Cycles. Qwen receives the original texture, the latest render, finish checks, and earlier settings. It may accept the result or propose another edit. The loop stops on acceptance, unchanged settings, repeated settings, or after **two revisions**. A run can therefore contain **one to three distinct renders**. Every pass starts from the same estimated maps.

| Code | Workflow | Behavior |
|---|---|---|
| B0 | CHORD only | Uses the four CHORD maps and renders once. No prompt processing, Qwen, retrieval or visual review. |
| B1 | Qwen single pass | One vision-guided plan without retrieval or visual review. |
| B2 | RAG single pass | Two Qwen reference selection steps followed by one vision-guided material proposal. |
| B3 | Visual review | B2 plus up to two revisions. Keeps the last distinct pass. |
| B4 | Best visual result | Default. Qwen compares eligible renders against the prompt and can test an intermediate roughness when two renders tie. |
| ALL | All shader notes | Qwen uses the full guide without embeddings or saved examples. The editor renders one Cycles comparison after approval. |

Choose **CHORD only → Render CHORD only** for an image-only baseline. The editor uses cached CHORD maps when available. The baseline keeps the source base color, normal, roughness and metalness maps at the requested resolution. Roughness and metalness values shown are spatial means. Normal strength and brightness are 1. Added height and clear coat are 0, so coat roughness has no effect. The standard five-map export uses a flat height channel for this baseline. No Qwen or embedding model is contacted. A fresh CHORD estimate can still count its own CLIP label tokens.

B0 renders separately from the current edit, locks and masks. To use its settings for an export, open **Lab → Run details → Inspect rendered material → Use CHORD maps**. This switches to textured roughness and metalness and honors locked values. Unlock the sliders for an exact baseline.

In **B1, B2 and All shader notes**, choose **Apply and render** to see a Cycles comparison in the result popup and in Lab. This adds rendering time and zero extra model tokens. Qwen does not score or revise the image. Study trials already render a final export and skip this extra editor step.

For a missing single-pass image, choose **Render saved settings** in Lab. Studio uses the recorded material, shape, light and map modes with the matching source and cached maps. The comparison and separate timing record go into the run’s `saved-preview/` folder. The original measurements and editor history stay intact.

**Automatic CHORD start (workflow 10).** Every new B0, B1, B2, B3, B4 and ALL run starts from the texture's original CHORD maps. Roughness and metalness come from the map averages. Normal strength and brightness start at 1, height and clear coat at 0, and inactive coat roughness at 0.2. For example, if B4 selects roughness 0.25 for a texture whose estimated mean is 0.47, B1 starts at 0.47. You can run the methods in any order without resetting the editor or running B0 first.

The first plan and any replan use the same baseline. Relative instructions such as “increase roughness by 10%” refer to that baseline. Explicit locks constrain the proposed and applied values separately. Within a run, B3 and B4 still review their latest render. Applying a result adds a history entry, cancelling keeps the current edit, and exporting uses the active editor values.

**Fair comparisons.** Keep the prompt, geometry, lighting, map modes and reference library fixed. For an unconstrained comparison, unlock the sliders and accept each automatic plan unchanged. New logs store `start_source` as `chord` and the seven starting controls in `initial`. Earlier editor runs keep their recorded **Start** values. A single door can illustrate workflow differences but cannot establish a general winner.

**B4 selection order**

1. Exclude passes that violate a lock, a confirmed manual edit or a required range. A verified exposure request also rules out an opposite metalness endpoint when a compatible pass exists. This guard uses the baked map mean at 8-bit precision. It applies to exposed metal versus effectively zero and opaque covering versus fully metallic. It skips custom masks, mixed coverage and explicit user overrides.
2. Select the highest average Qwen visual score among eligible renders. Each assessment rates request adherence, physical plausibility and texture detail from 1 to 5. The total is `2 × adherence + plausibility + detail`, up to 20 points. With multiple renders, Qwen scores the same candidates twice, moving every image and keeping the seed fixed. Each component is averaged across the two orders. Half points are possible. If only the first comparison succeeds, Lab shows a warning and uses that assessment.
3. In workflow 9, if two eligible renders tie after both scoring orders and differ only in roughness, B4 uses the remaining render slot to test the midpoint. The value must respect locks and required ranges and be distinct at 8-bit precision. For example, 0.15 and 0.47 give a third candidate at 0.31. All other settings stay fixed. The midpoint is a calculated candidate. Qwen decides how well it works by comparing all three finishes afresh. The first round stays in the run record. If the extra render or its scoring fails, the original pair keeps its scores.
4. If the leading scores still tie, Qwen compares those renders side by side against the requested change. The image has anonymous letters above each render. When available, the baked roughness and metalness averages travel with the letters. Qwen sees no pass numbers, earlier scores or slider checks. The same render must win in two different positions with the same seed. A model response of “tie” or identical images can end the comparison early.
5. If there is no confirmed preference, the highest averaged request-adherence score among the tied leaders wins. An exact tie keeps the earliest of those passes and Lab explains the fallback. Finish checks are slider diagnostics used for selection only when visual scoring is unavailable. Similarity to the original image no longer decides a tie. New highlights can change the shading of a preserved pattern.

For example, if all three passes meet the user's constraints and score 14, 20 and 8, Pass 2 wins even when Pass 3 meets more finish checks.

In the scoring rounds, each letter links a render to its control values and baked map averages. The source texture comes last and is excluded from scoring. The first round can include review feedback. The midpoint round omits prior feedback so every candidate receives the same context. For each letter Qwen must echo the measured metalness as a whole percentage. The app checks the labels and values and requests one correction for a mismatch or a contradictory adherence judgment. The CSV records `compare` and `compare_rotated`, plus `compare_midpoint`, `compare_midpoint_rotated` and `tie_break` when needed. These calls and retries count toward local tokens and elapsed time. The limit remains three renders, including the midpoint.

In **Lab → Run details → Cycles passes**, read **Why Pass … was selected**. The cards show the final scores. Expand **Qwen assessment** to compare the first and final rounds, or **How the tie was checked** to see each direct vote. Open any pass for the component scores and **Use these settings**. Your locks stay in effect. The plan and result dialogs show the workflow name so you can distinguish **B2 · RAG single pass** from **ALL · All shader notes** before recording a trial. Old runs keep their original measurements and selections.

These scores are internal selection signals. Independent human evaluation is still required to assess visual quality.

**Older projects.** [Workflow 7](workflows.py) introduced surface verification and two-order scoring. Version 6 gave Qwen visual scores priority over finish checks. Older records retain their original scores and selection. For pre-6 B4 runs, Lab can offer **Inspect Pass** when the saved ratings identify a different unique winner under the score-first rule. Choose **Use these settings** to create an undoable edit with the current locks. Start a new B4 run to get a fresh assessment.

Version 5 introduced model-selected references. Version 4 introduced the extra B4 tie checks. A historical B2 record without a workflow version represented the earlier full review. The UI labels it accordingly and migrates that editor mode to B4.

**Workflow 8** adds editor comparisons for B1 and B2 and introduces CHORD-only B0 for the editor and new studies. The bundled version 3 results used a scripted B0 preset. Frozen earlier study plans keep that preset when resumed. Keep those scores separate from the new CHORD-only baseline.

## Rendering

| View | Implementation | Best use |
|---|---|---|
| Fast preview | [ui/preview.js](ui/preview.js) shades a CPU canvas while the user drags controls. | Immediate feedback and map inspection |
| Live Cycles | [cycles_preview.py](cycles_preview.py) and [cycles_worker.py](cycles_worker.py) keep a background Blender session. Frames are 416 × 468 with four denoised samples. | Checking real ray-traced reflections in the editor |
| AI review | [engine.py](engine.py) requests 10-sample Cycles views with a 1024-pixel map long edge. | Deciding whether to revise a proposed material |
| Final export | [render.py](render.py) renders 32 samples at 960 × 1080 per side and saves a packed scene. | Inspecting, editing, and submitting the result |

Live Cycles waits about 240 ms after a control change, then sends the newest settings. It reuses the original frame while source, geometry, and light stay fixed. Dragging the split divider and zooming only change how existing images are displayed. A new render takes time. One packaged GPU check measured 5.61 seconds for the first pair and 1.28 seconds for a subsequent material update. These are example timings from one test. The worker releases the GPU after 40 seconds of inactivity and restarts on the next edit.

The original reference uses the input RGB texture on a Principled BSDF with roughness 0.65 and metalness 0. The edited material connects the estimated base color, roughness, metalness, a tangent normal node, a bump node, and coat parameters. The comparison uses the same object position, camera, and lighting for the two rendered views. In the saved scene the objects are side by side. Selecting a single view through [live.py](live.py) centers that version under the same lights.

**Export options.** Choose an editable Blender project, five PBR maps, material settings, or a combination. The 1K and 2K choices set the long edge of each exported map to 1024 or 2048 pixels while preserving aspect ratio. The 2K option resamples the existing estimates. CHORD inference still runs at 1024 × 1024.

A full export creates a new folder for every job.

```text
data/runs/<run>/export/
├── material.blend       Original and edited objects, packed images, shaders, camera and lights
├── comparison.png       Matched views assembled into a comparison
├── before.png           Original reference
├── preview.png          Edited reference
├── render.json          Blender version, backend, timing and render settings
├── settings.json        Material values, source hash, request and map configuration
└── maps/
    ├── basecolor.png    sRGB color
    ├── normal.png       Tangent-space orientation
    ├── roughness.png    Scalar reflection spread
    ├── metalness.png    Scalar conductor mask
    └── height.png       16-bit relative height
```

## Lab

Lab separates three kinds of evidence that serve different purposes.

### Run details

Choose a saved operation to see what the system did for that project. For an AI run, inspect **CHORD start**, **AI plan**, **Result**, manual changes, constraints, retrieved notes, and render passes. Click a pass to inspect the controls. **Use these settings** creates a new undoable version while respecting the current locks. You can open the output folder or raw metrics for further inspection.

### Token usage in CSV

The footer and **Lab → Run details** show Qwen, Nomic and CHORD usage for one run. The latest run appears when you open a project. Selecting an earlier run updates both displays. The completion popup shows the counts for the new run.

Choose **Lab → Run details → All runs (CSV)** to save a report anywhere on your computer. It includes one row per saved editor run across all projects. Match the local time in `recorded_at` and the workflow to the Lab dropdown, or filter by `project_id` and `run_id`. The export reads the original logs without rerunning any models. Separate benchmark trials stay in the Study reports.

| File | One row represents | What to look for |
|---|---|---|
| `data/tokens.csv` | A project and source file | Run count, Qwen calls, input, output and total tokens, Nomic input and CHORD CLIP input |
| `data/token_runs.csv` | A saved operation | Run ID, local recording time, status, workflow, version and token counts |
| `data/token_calls.csv` | A Qwen call | Run ID, phase, attempt, input, output and total tokens, including retries and B4 tie checks |

The tables describe the same activity at different levels. Sum a column in just one table to avoid counting the same tokens twice. Qwen totals include input and output from Ollama. Nomic search tokens and CHORD labels have separate columns. Blender contributes no model tokens. The reports measure usage on local hardware and exclude electricity and hardware costs.

**Reading the counts.** A blank means a count is unavailable. If any run is missing a count, that project total stays blank for the affected column. Cached CHORD maps add zero new tokens. The `chord_token_source` column distinguishes measured, reconstructed, cached and unavailable counts. Project totals are marked `reconstructed` if any included count was reconstructed, unless a count is unavailable.

**Refreshing the files.** Studio refreshes the CSVs after each editor job and saves a one-row `tokens.csv` in that job's folder. Failed and cancelled jobs retain their recorded usage. Active jobs are skipped. Unreadable logs are flagged in the runs table and excluded from totals. To rebuild the reports from saved logs without running any models, run `.\.venv\Scripts\python.exe usage.py` in the project folder. If Excel has a report locked, **All runs (CSV)** can still save a fresh copy under a different filename.

**CHORD token chart.** Open **Lab → Run details → Performance**. For each fresh extraction, [extract.py](extract.py) counts the CLIP attention mask for three built-in labels. The stock model uses 4 tokens for base color, 3 for normal and 6 for roughness and metalness together. That makes 13 input tokens including start and end markers. The encoder pads each label to 77 positions. Padding, pixels and your English edit request are excluded. This count describes the labels only. Use CHORD time and GPU memory to compare extraction workloads.

Cached edits display zero CHORD tokens and a cache message. For historical extractions that recorded the matching model and tokenizer revisions, the app reconstructs the count using the stock labels and marks it as estimated. A dash indicates missing data. The raw logs from these earlier runs stay unchanged.

A zero for a skipped language step is meaningful. A dash or `n/a` means the telemetry was unavailable. An editor project can reuse cached CHORD maps. For a fair fresh-processing comparison, use the study data.

### Examples

1. Create a material you would like to reuse, then open **Lab → Examples**.
2. Check the **current edit**, enter a descriptive caption, choose the category, and rate it. Selecting an older run in Run details does not change the material being saved.
3. Choose **Save approved example**. Studio saves a texture copy, caption, category, rating, settings, CHORD statistics, map modes, and a matching Cycles render. It reuses a matching render when possible.
4. Choose **Exclude** to keep an example out of future retrieval or **Include** to restore it. Only enabled examples rated 4 or 5 qualify. An empty library still allows retrieval from shader notes.

Example ratings curate the user's reference library. They are separate from Qwen's internal scores and the study's independent human ratings.

### Study

The dashboard shows planned, finished, valid, failed, pending, and rated trials. Select a metric to compare elapsed time, Qwen tokens, retrieval tokens, CHORD tokens (CLIP), peak GPU memory, valid exports, revisions, or human scores. **How do the methods differ?** explains the codes. **Timing and failures** shows stage-level measurements.

On the original laptop, the dashboard reads `evaluation/` and supports resuming studies or rating local renders. In a clean copy, **Course results** reads [results/snapshot.json](results/snapshot.json). The **Report and CSV** button opens the included measurements. That snapshot is read-only and contains no render queue.

## Study results

The 80-trial study and [historical retrieval check](results/retrieval_check.json) predate the current selector. The [version 5 retrieval check](results/retrieval_v5.json) and [32 request checks](results/intent_v5.json) use the expanded library. They are separate development results. The timing figures below describe the earlier study.

**Study ID `5f95c99532` · Full design · Completed on the RTX 4060 Laptop GPU**

The [study report](results/study.md), [80-row trial table](results/trials.csv), and [dashboard snapshot](results/snapshot.json) are the evidence for this section. [tasks.json](tasks.json) contains the eight source identifiers and exact English requests. The cases cover fabric, wood, a ceiling, chain, metal, titanium, a damp surface, and a dry matte surface.

Each input was processed by B0–B4 twice, giving 16 trials per workflow. The order was shuffled with seed 2026. The two starting seeds are 42 and 43 for Qwen, incremented by call. The CHORD worker's default and the final Cycles seed are 42. B0 never calls Qwen. The two repetitions share their underlying texture. The study contains **eight independent material cases**, with repeated measurements for each.

Every trial ran fresh CHORD inference and exported a sphere under matched Cycles lighting. There were no manual plan edits. The frozen corpus contained **14 shader notes and zero approved examples**. The B1/B2 comparison therefore measures the effect of retrieving notes in this configuration. The benefit of retrieving user examples remains untested in this study.

| Method | Valid exports | Median seconds | Median Qwen tokens | Median Nomic tokens | Total revisions |
|---|---:|---:|---:|---:|---:|
| B0 · Preset | 16/16 | 38.2 | 0 | 0 | 0 |
| B1 · Qwen | 16/16 | 50.6 | 1,117 | 0 | 0 |
| B2 · Retrieval | 16/16 | 57.3 | 1,260.5 | 23.5 | 0 |
| B3 · Visual review | 16/16 | 92.3 | 3,854 | 23.5 | 10 |
| B4 · Best pass | 16/16 | 107.8 | 5,811 | 23.5 | 10 |

The medians include fresh estimation and export. All five workflows ran CHORD once per trial. Across 80 trials the reconstructed total is **1,040 CHORD CLIP tokens** (13 per trial), separate from Qwen and Nomic. A fractional token median comes from averaging the two central values of 16 integer observations.

- **Total work.** The 80 measured trials took 5,872.56 seconds, about 97.9 minutes of active trial time. They consumed 158,223 Qwen input tokens and 15,690 output tokens, or **173,913 Qwen tokens**, plus **1,116 Nomic tokens**.
- **Setup and recovery.** Initial preparation and two resume checks used an additional 756 Nomic tokens. One interrupted attempt at trial 58 was archived and retried. Its 1,109 Qwen tokens are reported separately. Pauses, setup, and that archived attempt are excluded from the workflow comparisons.
- **Memory and reliability.** Peak device-wide usage reached 7,660.6 MiB of 8,188 MiB. NVML sampled the device every 100 ms, including other applications. The 80 counted trials had zero failed exports, review errors, comparison errors, schema errors, or recorded out-of-memory incidents.
- **Matched comparisons.** Subtracting the time for the same input and seed before taking the median showed an extra 7.00 seconds for B2 over B1, 25.23 seconds for B3 over B2, and 13.27 seconds for B4 over B3. These can differ from subtracting the medians in the table.
- **Pass selection.** B4 chose an earlier pass in 7 of the 9 trials that produced multiple renders. This shows that the selection step affected the output. Whether reviewers prefer those outputs remains open.

### What “verified” means

[study_report.py](study_report.py) checked the trial balance, seed and method records, fresh CHORD stages, settings, map dimensions, 16-bit height, and PNG integrity. [check_scenes.py](check_scenes.py) reopened the scenes in background Blender with embedded file scripts disabled. It checked the camera, Cycles settings, both material assignments, six packed images per scene, and required shader links.

**80 scenes, 400 maps, and 240 comparison or individual PNG views passed the checks.** These checks establish export integrity. They do not measure accuracy against ground-truth physical scans, in-game frame rate, or human visual preference.

### Remaining human evaluation

The original machine already has the blind review images. Use those to keep ratings paired with the measured runs.

1. On that machine, open **Lab → Study** and choose study `5f95c99532`. Enter a unique anonymous reviewer ID such as `R1`, then select **Start or continue rating**.
2. Show the reviewer the source texture, request, and rendered result without revealing the workflow. Rate **Request match**, **Physical realism**, and **Detail preserved** from 1 to 5. Use 1 for poor, 3 for acceptable, and 5 for excellent.
3. Select **Save and continue**. The same ID resumes the queue. Separate reviewer files are stored under `evaluation/<study>/ratings/`. The dashboard averages scores within each image before averaging images within a method.
4. For an offline review, give authorized reviewers only the blind review material and a copy of the latest blank CSV. Keep the original columns, use a unique filename per reviewer, and put completed CSVs in the study's `ratings/` folder. Keep `plan.json` and the mapping to methods private during rating.
5. After collecting scores, regenerate the report from the original study folder. State reviewer count and coverage. Compare methods on matched inputs and distinguish repeated observations from independent textures.

The submission ZIP contains no private source images or individual reviewer records from the study. Someone with only the ZIP can inspect the performance data and code. They need the original review set or a new local study to collect fresh ratings.

## Reproduction

### Check the installation

Use PowerShell from the folder containing `app.py`. The tests use isolated temporary projects and controlled model responses. They do not start an experiment. Run them while the application's GPU worker is idle.

```powershell
& .\.venv\Scripts\python.exe -B -m unittest -v
```

To test popup behavior in a hidden desktop window, run `& .\.venv\Scripts\python.exe -B check_dialogs.py`. This checks the pass viewer at two sizes, the B4 midpoint explanation, all six dialog backdrops, and the B2 and ALL labels from the editor through Lab. It uses a temporary sample project with simulated model and render results and leaves your runs untouched.

For actual Qwen and Nomic inference on the three agents’ requests, run the following checks. The [RAG guide](RAG.md#measuring-request-matching) explains the test criteria and limitations. The output files are separate from the supplied results.

```powershell
& .\.venv\Scripts\python.exe -B -X utf8 check_intent.py --output data/intent_repeat.json
& .\.venv\Scripts\python.exe -B -X utf8 check_intent.py --fresh --output data/fresh_repeat.json
& .\.venv\Scripts\python.exe -B -X utf8 check_retrieval.py --output data/retrieval_repeat.json
```

The commands below validate the planned inputs without starting inference. They require the CHORD example files listed in `tasks.json`.

```powershell
& .\.venv\Scripts\python.exe -B benchmark.py --profile full
& .\.venv\Scripts\python.exe -B benchmark.py --profile compact
& .\.venv\Scripts\python.exe -B benchmark.py --profile notes
```

| Profile | Runs | Purpose | Status in this package |
|---|---:|---|---|
| `full` | 80 | Compare B0, B1, B2, B3, and B4 | Completed and verified |
| `compact` | 48 | Compare B0, B1, and B4 | Available as an alternative design |
| `notes` | 32 | Compare B2 and ALL with examples disabled | Available to test retrieval against sending every note |

To deliberately start another full study, use **Lab → Study → Start study** or the following command. It creates a fresh folder, runs all GPU stages, and can take hours. Keep the laptop connected to power.

```powershell
& .\.venv\Scripts\python.exe -B -u benchmark.py --profile full --run
```

The runner freezes the plan, source hashes, rules, and eligible examples. It excludes exact prepared copies of the held-out inputs and checks for likely JPEG or resized derivatives using small RGB samples with similar aspect ratios. Crops or large transformations can evade this heuristic. Keep development sources independent of study inputs. Reference vectors are prepared before trial timing. Model digests, the CHORD revision, hardware, and setup counts for the completed study are in `results/snapshot.json`.

### Pause, resume, and report

**Pause after current trial** saves the completed work. **Resume unfinished trials** uses the stored plan and references. The runner checks the input hashes and Ollama model digests. It skips finished trials, preserves logged failures, and archives an interrupted attempt before retrying it. The code and external environments must still be kept consistent for a meaningful comparison.

For a paused study, substitute its ten-character local ID in the resume command. The included full study has already finished.

```powershell
& .\.venv\Scripts\python.exe -B -u benchmark.py --resume 0123456789
```

The following commands use the **original laptop's complete study directory**. The first rebuilds the local results table and summary. The second checks the images, reopens the Blender scenes, and writes a report under the study's `report/` folder. Rebuilding summaries preserves reviewer files.

```powershell
& .\.venv\Scripts\python.exe -B benchmark.py --summarize .\evaluation\5f95c99532
& .\.venv\Scripts\python.exe -B study_report.py 5f95c99532
```

To replace the shareable measurements after collecting new evidence, run `study_report.py 5f95c99532 --course` with the same interpreter. This writes `results/study.md`, `results/trials.csv`, and `results/snapshot.json`. Keep the original measurements available when comparing revisions.

### Package the project

```powershell
& .\.venv\Scripts\python.exe -B pack.py
```

[pack.py](pack.py) builds and checks `MaterialStudioDesktop.zip` one directory above the project. It uses an explicit file list. Add any new runtime files or assets to that list before packaging. The ZIP contains the desktop source, setup files, VS Code configuration, sample assets, demo, tests, and shareable results. Local projects, reference images, private study records, model weights, environments, and Git history are excluded. Use the newly built archive when handing off the project. A remote Git repository can be missing uncommitted changes.

## Code guide

### Follow an edit through the source

1. [ui/index.html](ui/index.html) defines the screens and dialogs. [ui/studio.css](ui/studio.css) handles the dark interface, mint accents, responsive panels, and equal-sized gallery tiles. [ui/studio.js](ui/studio.js) manages editor state, project switching, slider changes, history, plan approval, and exports.
2. [app.py](app.py) embeds the UI in PySide6 Qt WebEngine. JavaScript sends JSON through Qt WebChannel to `Bridge.request`. `Bridge.work` runs long tasks in a worker thread. Signals deliver progress, a proposed plan, preview frames, results, or errors. The proposal waits for `Bridge.decide` before proceeding.
3. [projects.py](projects.py) owns `Project`, `Version`, `Surface`, project storage, map caching, and `bake`. [materials.py](materials.py) handles input normalization and height reconstruction. [extract.py](extract.py) is the separate CHORD process.
4. [engine.py](engine.py) coordinates `run_job → suggest → decision → review → best_pass` as required by the workflow. Export uses `export → bake → render`. [workflows.py](workflows.py) defines workflow IDs. [guidance.py](guidance.py), [references.py](references.py), [rules.json](rules.json), and [advisor.py](advisor.py) handle request checks, retrieval, and model access.
5. [ui/preview.js](ui/preview.js) draws the fast preview. [cycles_preview.py](cycles_preview.py) schedules interactive renders and drops obsolete requests. [cycles_worker.py](cycles_worker.py) runs inside Blender. [geometry.py](geometry.py), [render.py](render.py), [comparison.py](comparison.py), and [live.py](live.py) build the objects, shader, matched views, comparison image, and Blender controls.
6. [runtime.py](runtime.py) handles model and renderer discovery, Windows process locks, subprocess logs, stage timers, token accounting, and GPU telemetry. [usage.py](usage.py) reports usage per project, run and Qwen call.
7. [ui/lab.js](ui/lab.js) draws the study dashboard and blind rating interface. [pipeline.py](pipeline.py) runs an isolated trial. [benchmark.py](benchmark.py) manages plans, checkpoints, summaries, reviewer files, and aggregation. [study_report.py](study_report.py) and [check_scenes.py](check_scenes.py) verify the results. [test_studio.py](test_studio.py) contains the automated tests.

### Where state lives

| Relative location | Contents | In the ZIP |
|---|---|---|
| `assets/` and `demo/` | Original samples, prepared maps, and an example comparison scene | Yes |
| `results/` | Shareable study summary, 80 trial rows, dashboard data and separate retrieval and request checks | Yes |
| `data/last.json` and `data/projects/<id>/` | Last open project, imported original, working texture, optional mask, settings, and history | No |
| `data/cache/` | Prepared CHORD estimates by input hash and cached text vectors | No |
| `data/examples/` | Approved local references with captions, settings, source copies, and renders | No |
| `data/runs/<run>/` | `metrics.json`, inference and Blender logs, pass folders, and exports | No |
| `evaluation/<study>/` | Frozen inputs and references, state, job logs, individual scenes, review images, ratings, and summaries | No |
| `.venv/` and the external CHORD checkout | Local Python dependencies and model runtime | No |

### Important fixes and constraints

| Symptom or risk | Current behavior and where to look |
|---|---|
| Screen flashes during upload | `app.py` waits for the file choice and handles import plus estimation as one operation. `ui/studio.js` uses the status bar for cache hits and opens one progress dialog for fresh CHORD work. `ui/preview.js` decodes the texture and maps before swapping them together. |
| Live render stays unchanged after a slider moves | The Blender process stays open, while Cycles persistent render data is disabled. Updated maps replace the image data blocks. Compare the pixels of the edited frame and ensure the original is unchanged. |
| User instructions are overridden | Check `guidance.requirements`, `engine.respect_locks`, `engine.decision`, and `manual_overrides` in the run record. Distinguish numeric constraints from soft finish checks. |
| A run fails after a good render | Inspect `review_error`, `comparison_error`, `stop_reason`, `selected_pass`, and the saved pass folders. Lab exposes the retained result and retry action. |
| GPU memory is tight | Studio serializes GPU jobs for one installation. CHORD exits after inference, Ollama is asked to unload models between stages, and Live Cycles stops before GPU-heavy work. Other applications and separate copies can still compete for VRAM. |
| The dashboard seems to show perfect completion for a partial study | Compare planned, valid, failed, and pending counts. The valid rate among finished attempts and the share of the entire plan are separate measurements. |
| An older rating form appears incomplete | Each reviewer has a separate CSV. A larger resumed review set can generate a new numbered blank template. Rebuilding the summary preserves earlier answers. |

### Troubleshooting

- **A dialog flickers on hover.** Restart Studio after updating the UI files. If it persists, close Studio and run `start-software-ui.cmd`. This switches WebEngine compositing and 2D canvas drawing to the CPU for that session. CHORD, Qwen and Blender keep their usual GPU settings. Use `start.cmd` to return to the standard interface.
- **The app will not start.** Check `.venv\Scripts\python.exe`, run `setup.cmd` if needed, then run `app.py` from PowerShell to see the error. Look in `data/errors.log` and `data/interface.log` when present.
- **A new texture stays in draft.** Check the format and size, `CHORD_REPO`, cached model files, the separate CUDA interpreter, and the run's `chord.log`. Close other GPU-heavy applications and use **Generate maps**.
- **An AI suggestion fails.** Check `ollama list` for the exact model tags and confirm that the local service responds. B1 can isolate Qwen from retrieval. B2 can test retrieval without a Cycles review.
- **Live Cycles or export fails.** Confirm `BLENDER_EXE` and an available OptiX device. Check the job's Blender log and available VRAM. The editor's fast preview can still be used for prepared materials.
- **The dashboard shows recorded results with no rating button.** This is the shareable snapshot. Blind review requires the original local `evaluation/` files.
- **The scene opens without custom comparison controls.** Use **Open in Blender** from the application so the session loads `live.py`. A directly opened `.blend` still contains the meshes and materials.

## Continuing the project

The current system is ready for a course demonstration. A useful next step is to complete the blind ratings and compare matched results. If the question is whether retrieving a few relevant notes helps more than supplying every note, the separate 32-run `notes` profile is designed for that comparison. A study of approved examples would need a separate, frozen development library and an explicit comparison with the same workflow using notes alone.

**Regression checks before another handoff**

- Run the automated suite. Keep the tests for percentage language, negation, locks, editable plans, interrupted reviews, independent height, held-out inputs, rating preservation, resume behavior, and token accounting.
- Verify the packaged desktop layout at small and large window sizes. Check file-picker cancellation, a fresh import, a cache hit, a failed import with draft recovery, and a retry.
- In Live Cycles, change roughness and metalness. The edited render should change while the original stays fixed. Changing geometry should update both sides.
- Open the rebuilt ZIP in a clean writable directory. Confirm **Lab → Study** shows the recorded results, then open the report and CSV without local projects or private study logs.

The automated tests are included in the project. The additional desktop and real GPU checks were performed separately on the development laptop. Screens from 920 × 640 through 1920 × 1080 were exercised. The clean-package check confirmed that the dashboard could display all 80 results without the private study directory.

### Short explanation for a teacher

> I built a local application that turns a color image and an English request into an editable PBR material. CHORD estimates maps from the texture. Qwen interprets the requested change, chooses references from 124 shader notes and proposes seven Blender settings. The user can correct the plan. Blender renders the surface, and Qwen can revise it up to twice. I test how well it follows requests by comparing the proposed and applied controls with predefined targets. My earlier 80-trial study measured the previous workflow. Independent visual ratings are still pending.

The shader notes draw on the [Blender Principled BSDF manual](https://docs.blender.org/manual/en/latest/render/shader_nodes/shader/principled.html) and the [Adobe PBR guide](https://www.adobe.com/us/learn/substance-3d-designer/web/the-pbr-guide-part-2). The code and documentation were developed with OpenAI Codex assistance.

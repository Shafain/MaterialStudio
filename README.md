# Material Studio

**Option A · A local LLM application for remastering textures**

Start with one color texture. Edit its surface properties by hand or ask a local vision model to suggest changes. Inspect the result, correct any setting, and export an editable Blender project with the original and edited objects.

**For a course demonstration**, open **Lab → Study** to inspect the measured results when the submission includes the `results/` folder. The report and trial CSV are available there without starting any models. The sample projects also work offline after desktop setup.

![Original and polished marble on identical spheres under matched Cycles lighting](demo/comparison.png)

## Run on the configured Windows laptop

1. Double-click **start.cmd**. In VS Code, open this folder and press **Ctrl+Shift+B** to run the same launcher. The Python entry point is **app.py**. You can also run the following command in PowerShell from the project folder.

   ```powershell
   & .\.venv\Scripts\python.exe -B app.py
   ```

2. Start with **Verde marble**. Choose **Split**. Drag the divider over the material, then move **Light**. Switch between Sphere, Plane and Cube. For ray tracing, select **Live Cycles** and wait for the OptiX time. Select **Zoom 2×** to inspect the center of the render.
3. Raise roughness from **0.18** to **0.75**. The highlight spreads out. Lock metalness at **0.00** to protect it from presets and AI changes. Press **Ctrl+Z** to undo, **Ctrl+Y** to redo, or select a saved version in **History**.
4. To try AI, enter *Make the surface more matte. Keep the fine veins visible.* Choose **Qwen single pass** for one suggestion or **Best visual result** for retrieval, visual review and pass selection. Click **Suggest with AI**. The app opens a plan before applying changes. Check the proposed values and press **Apply and review** or **Apply settings**. Every control remains editable afterward. Use **Restore suggestion** to undo your manual changes to an AI result.
5. Choose **Export → Generate export → Open in Blender**. The original is on the left. The PBR version is on the right. In the Blender viewport header use **Original**, **Both** or **Edited** to compare them. Single-object views center each material at the same point under the same lights. Orbit with the middle mouse button. The exported scene contains meshes, UVs, camera, lights, shader nodes and packed textures.

For an instant demonstration, **Projects → Verde marble → Export** offers the last local export or a bundled example. You can open [the sample .blend](demo/material.blend) directly with Blender. Press **Z → Rendered** for live Cycles or **F12** to render the pair. The comparison controls load only when the app starts Blender. The bundled marble scene uses a manual preset and cached CHORD estimates.

## Compare the two surfaces

**Fast preview** updates while you drag. It approximates the material in the editor. **Live Cycles** sends the newest settings to a local background Blender session after a short pause in your edits. It renders at 416 × 468 with four denoised samples. The two images share the same lighting, geometry and camera. Moving the divider or changing zoom only changes the view. The original is reused until the shape, light or texture changes. The process releases the GPU after 40 seconds of inactivity. Your last frame stays on screen, and the next edit starts Blender again.

Select **Live Cycles** again to switch it off. A final Blender export uses 32 samples at 960 × 1080 per side. Original shows the input with a neutral shader. Edited uses the generated maps and your settings. This is a material preview on simple objects. No game files are required.

## Import and edit a new texture

**Upload** and **Projects → New from texture** accept PNG, JPEG, BMP, WebP and TIFF. Use at least 64 pixels on each side and at most 36 megapixels. The app copies the original, makes an RGB working image with a maximum edge of 2048 pixels, and runs CHORD. Alpha is discarded in the working copy. Budget extra time on the first inference. The header shows available GPU memory on wider screens. Close GPU-heavy programs before starting a new CHORD task on an 8 GB laptop. A fresh import uses one progress dialog. A cache hit may open immediately. If estimation fails, the source stays in a draft. Use **Generate maps** to retry after freeing GPU memory.

**Review the proposed edit** lets you compare the starting controls and the AI suggestion. Locks keep their starting values. For a retrieval workflow, expand **Shader notes and examples** to see the sources. Change the material type or untick an example and choose **Update suggestion** to plan again. Excluding an example here applies only to this suggestion. Edit an unlocked number to keep that value through the visual review. **Cancel** leaves the material as it was and preserves the measured token count.

A starting roughness of 0.38 gives 0.456 for *increase roughness by 20%*, 0.304 for *roughness 20% lower* and 0.20 for *set roughness to 20%*. The sliders show two decimal places. Use simple instructions and verify the plan.

| Control | What to look for |
|---|---|
| Roughness | A low value sharpens reflections. A high value spreads them. |
| Metalness | Use 0 for fabric and stone, 1 for exposed metal. |
| Normal strength | Controls the fine detail visible under moving light. |
| Brightness | Multiplies base color in linear light. 1 keeps the estimate. |
| Height | Controls bump strength in Blender. It is independent of Normal strength. The map encodes relative height, and the slider sets bump strength. |
| Clear coat and coat roughness | Adjust the strength and sharpness of the top reflection. |

**Advanced** offers uniform maps or preservation of estimated spatial variation around the slider target. Clipping can shift the resulting average. For custom metalness masks, white applies the slider, black keeps CHORD, and gray blends them. Locks protect values from suggestions and presets. Manual input always works. History records the last 60 parameter versions including the starting version. The light, shape, locks, map modes and mask are project-wide.

Each export has its own folder under `data/runs/<run>/export/`. The five PNG maps are base color, tangent normal, roughness, metalness and 16-bit relative height. CHORD estimates four maps at 1024 × 1024. The 2K option resamples them, preserving the input aspect ratio on export. The original shader uses the input RGB texture, roughness 0.65 and zero metalness. Comparison PNGs use the same camera position and lighting for both passes.

## What the local models do

- **Ubisoft CHORD** estimates base color, normals, roughness and metalness. The height reconstruction integrates the normal field. Reopening a project reuses estimates keyed by the prepared image hash.
- **Qwen3.5 4B** runs through Ollama. It sees the original texture, the request, starting and current controls, locks, map modes and CHORD statistics. It returns a structured `apply_material` or `accept_preview` call. The model weights stay fixed.
- **Retrieval-augmented generation (RAG)** uses Nomic Embed Text and FAISS locally. The editor searches the shader notes in `rules.json` and your approved examples separately. It combines semantic similarity with material category and request cues. Example ranking also considers the CHORD means and your rating. Up to three notes and two relevant examples go into Qwen’s prompt. Example inputs are text, statistics and settings. Their images stay in the library for inspection. The vector cache is keyed by text and model version.
- **Request checks** validate the schema and numerical limits on every call. They reapply locks, recognized numerical targets such as *roughness 0.35* and simple requests like *make it darker*. A lock wins over a conflicting instruction. Brightness changes are measured against the original slider value throughout the review. The English checks are limited heuristics. Inspect the detected constraints in Lab and use locks for exact control.
- **Visual review** renders the proposed material with Blender Cycles and OptiX. Qwen sees the original texture and the current preview. It can accept or revise the material up to twice. Unchanged or repeated settings stop the loop. Each pass starts from the same CHORD maps. Later passes reuse the original view from the first render. If a review fails after a valid render, the editor keeps a validated pass, flags the interruption and offers **Retry suggestion** in Lab.
- **Pass selection** in B4 rejects renders that violate required ranges or locks. It favors the most matching finish cues, such as a smooth coat or low roughness for a wet finish. When several passes meet the same number of cues, the highest Qwen visual score wins. Qwen compares the images in one call and scores request adherence, physical plausibility and detail from 1 to 5. Adherence counts twice for a total of up to 20 points. Ties keep the earliest pass. If comparison fails, the app records the failure and uses finish checks and render order. A single render needs no comparison call. The cues and scores are heuristics. Use independent human ratings for the study.
- **Manual editing** requires no language model. The procedural samples and their CHORD maps ship with the project. They contain no game or Unreal Engine assets.

## Choose a workflow

| Code | Workflow | What it measures |
|---|---|---|
| B0 | Scripted preset, study only | Fixed rules applied to CHORD estimates |
| B1 | Qwen single pass | One vision-guided suggestion with no retrieval |
| B2 | RAG single pass | B1 with relevant rules and eligible examples |
| B3 | Visual review | B2 with up to two visual corrections, using the last distinct pass |
| B4 | Best visual result, default | B3 with selection among valid passes |
| ALL | All shader notes | One Qwen pass with the complete rulebook and no examples or embedding call |

Older projects with the original full review selected open in B4. Lab and the token report label historical B2 jobs as **Earlier full review**. Their run records and existing slider values are preserved.

## Build a local example library

1. Use a sample or upload a texture. Try *Give it a wet, dark satin finish* on Chestnut leather. Lock metalness at zero. Run **Best visual result** and inspect the render.
2. Open **Lab → Run details** to inspect individual passes, request checks, retrieved notes, example matches, token counts and stage times. Select a pass thumbnail to inspect its controls. **Use these settings** creates an undoable history entry with the current locks, shape, light and map modes.
3. Adjust the result manually if needed. In **Lab → Examples**, review the current settings, describe the actual result, choose the material category and give your own rating. The approval form always applies to the current editor settings. Selecting an older run only changes the evaluation panel.
4. Click **Save approved example**. Material Studio stores a working texture, CHORD statistics, controls, modes, caption, rating and matching Cycles render under `data/examples/`. It reuses a matching recorded render or calls Blender for a fresh preview. Repeating the same texture, category, instruction and map configuration updates that entry.
5. Only enabled examples rated **4 or 5** can guide similar requests. Choose **Exclude** to keep an example out of retrieval. **Include** restores it. An empty library uses the shader notes alone. Saving examples never changes model weights.

## Evaluation

**Lab → Run details → Token report** groups Qwen input and output by project and run, including retries and visual comparisons. Nomic input is counted separately. Missing telemetry is marked unavailable. Device memory sampling covers all GPU activity every 100 ms. A cached project run excludes the original CHORD computation. Exports use zero language tokens.

**Lab → Study** offers three designs. The full **80-run** comparison uses B0 through B4. The shorter **48-run** comparison uses B0, B1 and B4. The **32-run** comparison tests B2 against ALL with the example library disabled for both. Each design uses eight held-out inputs and two seeds. The app asks for confirmation before starting. These jobs can take several hours. Keep the laptop plugged in. Select a metric above the chart to compare workflows. Expand **How do the methods differ?** and **Timing and failures** for detail.

- **Pause after current trial** finishes the active job, saves results, and gives the GPU back to the editor. **Resume unfinished trials** uses the same frozen plan and model versions. It skips completed trials and preserves logged failures. An interrupted job is archived before it is retried.
- **Blind review** is available for completed local results when the study is paused or finished. Enter a separate ID such as `R1` for each reviewer. The reviewer sees the input, prompt and result without the method name. **Save and continue** stores scores in `ratings/<id>.csv`. Returning with the same ID resumes the queue. The chart averages reviewers for each render before averaging renders for each method.
- **Course results** is a read-only snapshot in the submission. It includes summary data and per-trial measurements. Local image files and reviewer records stay on the original machine.

Each study freezes the rules and eligible examples, excluding all eight test textures by normalized pixel hash. The filter also compares 32 × 32 RGB samples of similar aspect ratios to catch close JPEG or resized copies. Crops and significant edits can evade the check. Use unrelated development textures for saved examples. The reference vectors are prepared outside timed trials. Setup seconds, embedding tokens and later cache misses are recorded separately. Each trial runs fresh CHORD inference, applies its workflow and exports the same sphere under matched Cycles lighting. The study records run-level CSV metrics, a summary, anonymous review folders and a blank rating form under `evaluation/`. Keep the frozen metadata private. For an offline review, share only the review folder with authorized reviewers. Give each person a copy of the latest blank CSV, preserve its column names, and store their completed copy in the study’s `ratings/` directory with a unique reviewer ID for its filename. Rate instruction adherence, physical plausibility and detail preservation from 1 to 5. Compare matched inputs across methods alongside latency, peak memory, token usage, schema errors, comparison failures and valid exports. The full comparison measures retrieval with any eligible examples available at the start. The notes comparison isolates rule selection.

The commands below check inputs and run offline tests without launching an experiment. To launch an actual study from PowerShell, add `--run` to the relevant benchmark command.

```powershell
& .\.venv\Scripts\python.exe -B benchmark.py
& .\.venv\Scripts\python.exe -B benchmark.py --profile compact
& .\.venv\Scripts\python.exe -B benchmark.py --profile notes
& .\.venv\Scripts\python.exe -B -m unittest -v
```

To continue a paused study from PowerShell or generate a report after completion, substitute the study ID from Lab for `0123456789`. The report command reopens scenes in background Blender, verifies the packed images and shader links, checks the exported maps and writes the report under that study's `report/` folder. Add `--course` to write the shareable snapshot under `results/` for the next build.

```powershell
& .\.venv\Scripts\python.exe -B benchmark.py --resume 0123456789
& .\.venv\Scripts\python.exe -B study_report.py 0123456789
```

## Setup on another Windows PC

- Extract the ZIP to a writable folder. Install [uv](https://docs.astral.sh/uv/) and run **setup.cmd** to create the Python 3.12 desktop environment. The three sample projects and manual map export work without new model inference. A direct view of the demo only needs Blender.
- For new Blender renders, install Blender with Cycles and an NVIDIA OptiX device. This project was tested with Blender 5.2 on an RTX 4060 Laptop GPU. Set `BLENDER_EXE` if Blender is outside the default installation folders.
- For prompts, install [Ollama](https://ollama.com/) and run `ollama pull qwen3.5:4b` and `ollama pull nomic-embed-text`. The application uses the local server on 127.0.0.1 port 11434.
- For fresh imports and the study, set up [Ubisoft CHORD](https://github.com/ubisoft/ubisoft-laforge-chord) with its CUDA dependencies and a separate `.venv/Scripts/python.exe` inside its repository. Set `CHORD_REPO` to that folder. Follow the repositories' access and installation instructions for [CHORD weights](https://huggingface.co/Ubisoft/ubisoft-laforge-chord) and the [SD 2.1 base configuration](https://huggingface.co/sd2-community/stable-diffusion-2-1-base). Populate the local Hugging Face cache by running the upstream example first. The worker loads cached files offline.
- **Where to read the code**. `app.py` hosts the local Qt UI in `ui/`. `projects.py` stores edits and bakes maps. `engine.py` coordinates inference, retrieval, validation and export. `advisor.py` communicates with Ollama. `extract.py` runs CHORD. `render.py`, `geometry.py` and `live.py` handle exported Blender scenes. `cycles_preview.py` and `cycles_worker.py` update the live render. `ui/lab.js` draws the study dashboard and collects reviewer scores. `guidance.py` checks requests, `references.py` manages retrieval and `workflows.py` defines the methods. `pipeline.py` and `benchmark.py` run the controlled study.
- To rebuild the submission ZIP, run `& .\.venv\Scripts\python.exe -B pack.py`. The package includes listed code, original samples, demo files and the verified course results when present. Keep local projects, approved examples, weights, environments and run logs private.

The shader notes draw on the [Blender Principled BSDF manual](https://docs.blender.org/manual/en/latest/render/shader_nodes/shader/principled.html) and the [Adobe PBR guide](https://www.adobe.com/us/learn/substance-3d-designer/web/the-pbr-guide-part-2). Code and documentation were developed with OpenAI Codex assistance.

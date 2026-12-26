# Material Studio

**Option A · A local LLM application for remastering textures**

Start with one color texture. Edit its surface properties by hand or ask a local vision model to suggest changes. Inspect the result, correct any setting, and export an editable Blender project with the original and edited objects.

![Original and polished marble on identical spheres under matched Cycles lighting](demo/comparison.png)

## Run on the configured Windows laptop

1. Double-click **start.cmd**. In VS Code, open this folder and press **Ctrl+Shift+B** to run the same launcher. The Python entry point is **app.py**. You can also run the following command in PowerShell from the project folder.

   ```powershell
   & .\.venv\Scripts\python.exe -B app.py
   ```

2. Start with **Verde marble**. Choose **Split** and drag **Light**. Switch between Sphere, Plane and Cube. The editor draws a fast approximation. The final lighting and reflections are ray traced in Blender.
3. Raise roughness from **0.18** to **0.75**. The highlight spreads out. Lock metalness at **0.00** to protect it from presets and AI changes. Press **Ctrl+Z** to undo, **Ctrl+Y** to redo, or select a saved version in **History**.
4. To try AI, enter *Make the surface more matte. Keep the fine veins visible.* Choose **Qwen single pass** for one suggestion or **Full visual review** for retrieval and up to two corrections. Click **Suggest with AI**. Every control remains editable. Use **Restore suggestion** to undo your manual changes to an AI result.
5. Choose **Export → Generate export → Open in Blender**. The original is on the left. The PBR version is on the right. In the Blender viewport header use **Original**, **Both** or **Edited** to compare them. Single-object views center each material at the same point under the same lights. Orbit with the middle mouse button. The exported scene contains meshes, UVs, camera, lights, shader nodes and packed textures.

For an instant demonstration, **Projects → Verde marble → Export** offers the last local export or a bundled example. You can open [the sample .blend](demo/material.blend) directly with Blender. Press **Z → Rendered** for live Cycles or **F12** to render the pair. The comparison controls load only when the app starts Blender. The bundled marble scene uses a manual preset and cached CHORD estimates.

## Import and edit a new texture

**Upload** and **Projects → New from texture** accept PNG, JPEG, BMP, WebP and TIFF. Use at least 64 pixels on each side and at most 36 megapixels. The app copies the original, makes an RGB working image with a maximum edge of 2048 pixels, and runs CHORD. Alpha is discarded in the working copy. Budget extra time on the first inference. Close GPU-heavy programs before starting a new CHORD task on an 8 GB laptop.

| Control | What to look for |
|---|---|
| Roughness | A low value sharpens reflections. A high value spreads them. |
| Metalness | Use 0 for fabric and stone, 1 for exposed metal. |
| Normal strength | Controls the fine detail visible under moving light. |
| Brightness | Multiplies base color in linear light. 1 keeps the estimate. |
| Height | Controls bump strength in Blender. Height is relative, not measured displacement. |
| Clear coat and coat roughness | Adjust the strength and sharpness of the top reflection. |

**Advanced** offers uniform maps or preservation of estimated spatial variation around the slider target. Clipping can shift the resulting average. For custom metalness masks, white applies the slider, black keeps CHORD, and gray blends them. Locks protect values from suggestions and presets. Manual input always works. History records the last 60 parameter versions including the starting version. The light, shape, locks, map modes and mask are project-wide.

Each export has its own folder under `data/runs/<run>/export/`. The five PNG maps are base color, tangent normal, roughness, metalness and 16-bit relative height. CHORD estimates four maps at 1024 × 1024. The 2K option resamples them, preserving the input aspect ratio on export. The original shader uses the input RGB texture, roughness 0.65 and zero metalness. Comparison PNGs use the same camera position and lighting for both passes.

## What the local models do

- **Ubisoft CHORD** estimates the four surface maps from the texture. The height reconstruction integrates the normal field. Reopening a project reuses estimates keyed by the prepared image hash.
- **Qwen3.5 4B** runs through Ollama on the laptop. It sees the original texture and receives the instruction, current controls, locks and CHORD statistics. It proposes a structured material edit. Python validates the seven values and reapplies locks before rendering.
- **Retrieval-augmented generation (RAG)** runs in Full visual review. Nomic Embed Text embeds the instruction and local shader notes in `rules.json`. FAISS finds the three closest notes by normalized vector similarity. These are passed to Qwen. The notes and scores appear in **Lab**. Changing the notes invalidates their vector cache.
- **Visual review** uses Blender Cycles with OptiX. Qwen reads the source and current render. It may accept it or revise the controls. Identical settings end the loop early. The second revision receives a final render and ends the process. Every pass starts from the same estimated maps.
- **Manual editing** requires no language model. The sample textures and their CHORD maps ship with the project. The procedural samples are original and contain no game or Unreal Engine assets.

## Lab and evaluation

Open **Lab** after an edit. Select the suggestion run to see model usage, retrieved notes and stage times. A separate export uses zero language tokens. **Token report** groups Qwen input and output by project and run. Nomic input appears separately. Missing telemetry is marked unavailable. The device memory peak samples total GPU usage every 100 ms, including other applications. A cached map run excludes the original CHORD computation.

For example, one successful full review of the leather sample used 3,766 input and 379 output tokens across three Qwen calls, plus 500 Nomic input tokens. It made two corrections in 208.6 seconds with cached maps. Metalness stayed locked at zero. These are measurements from one development run. Its stronger highlights are visible, but it left brightness at 1 despite the request for darker leather. That gives a useful example of where manual correction helps. Failed runs also count toward project totals if they consumed tokens.

**Lab → Study** can launch a separate evaluation on eight held-out textures, three methods and two repetitions. B0 uses a scripted preset, B1 uses one Qwen pass and B2 adds retrieval and visual feedback. Each trial uses fresh CHORD estimates and the same sphere export. B2 measures the combined effect of retrieval and review. The study writes per-run CSV, a summary, anonymous review folders and blank rating forms under `evaluation/`. Rate instruction adherence, plausibility and detail from 1 to 5. No study results or ratings are assumed. To check inputs without running the study, use the first command below. The second runs offline unit tests.

```powershell
& .\.venv\Scripts\python.exe -B benchmark.py
& .\.venv\Scripts\python.exe -B -m unittest -v
```

### Optional local fine-tuning

1. Edit a texture until the parameters match your intent. In **Lab** review the initial and final values, enter an accurate instruction and click **Save approved example**. Only approved examples enter `data/examples/`. Repeating an identical input replaces its label.
2. Collect many diverse examples on different textures. Two distinct textures unlock a technical test, with at least one held out for validation. This minimum cannot establish generalization. Keep study textures out of training.
3. Expand **Local fine-tuning**, choose **Train adapter**, and confirm. This is the only UI action that trains. A separate Qwen3.5 2B text model learns a mapping from instructions, estimated map means and map modes to numerical controls. It uses supervised LoRA on the query and value projections, rank 8, three epochs, and batch size 1. CHORD and the 4B visual reviewer stay frozen.
4. Inspect train and validation loss. Select the saved adapter, return to **Editor**, select **Local adapter**, and request a suggestion. This mode is a separate single-pass comparison. It does not inspect images directly. Invalid outputs leave controls unchanged. Select **No adapter** to disable it. Adapter quality requires testing after training.

## Setup on another Windows PC

- Extract the ZIP to a writable folder. Install [uv](https://docs.astral.sh/uv/) and run **setup.cmd** to create the Python 3.12 desktop environment. The three sample projects and manual map export work without new model inference. A direct view of the demo only needs Blender.
- For new Blender renders, install Blender with Cycles and an NVIDIA OptiX device. This project was tested with Blender 5.2 on an RTX 4060 Laptop GPU. Set `BLENDER_EXE` if Blender is outside the default installation folders.
- For prompts, install [Ollama](https://ollama.com/) and run `ollama pull qwen3.5:4b` and `ollama pull nomic-embed-text`. The application uses the local server on 127.0.0.1 port 11434.
- For fresh imports and the study, set up [Ubisoft CHORD](https://github.com/ubisoft/ubisoft-laforge-chord) with its CUDA dependencies and a separate `.venv/Scripts/python.exe` inside its repository. Set `CHORD_REPO` to that folder. Follow the repositories' access and installation instructions for [CHORD weights](https://huggingface.co/Ubisoft/ubisoft-laforge-chord) and the [SD 2.1 base configuration](https://huggingface.co/sd2-community/stable-diffusion-2-1-base). Populate the local Hugging Face cache by running the upstream example first. The worker loads cached files offline.
- For optional LoRA, run **setup-training.cmd** to install the separate CUDA environment, download [Qwen3.5 2B](https://huggingface.co/Qwen/Qwen3.5-2B) and run an inference check. Installation needs internet access. Subsequent model operations are local.
- **Where to read the code**. `app.py` hosts the local Qt UI in `ui/`. `projects.py` stores edits and bakes maps. `engine.py` coordinates inference, retrieval, validation and export. `advisor.py` communicates with Ollama. `extract.py` runs CHORD. `render.py`, `geometry.py` and `live.py` handle Blender. `training.py` and `train_worker.py` manage adapters. `pipeline.py` and `benchmark.py` run the controlled study.
- To rebuild the submission ZIP, run `& .\.venv\Scripts\python.exe -B pack.py`. Only listed code, original samples and demo files are included. Keep local projects, training data, weights, environments and run logs private.

The shader notes draw on the [Blender Principled BSDF manual](https://docs.blender.org/manual/en/latest/render/shader_nodes/shader/principled.html) and the [Adobe PBR guide](https://www.adobe.com/us/learn/substance-3d-designer/web/the-pbr-guide-part-2). Code and documentation were developed with OpenAI Codex assistance.

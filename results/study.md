# Material Studio study

**80 of 80 trials produced verified Blender exports.** Blender reopened all 80 successful files. Each contained the original and edited objects, a camera, connected shader nodes and six packed images. The five exported PNG maps and three rendered views per trial also passed file checks.

## Results by workflow

Times and token counts are medians per valid export. Peak memory is the maximum device-wide reading during that workflow. All times are in seconds.

| Workflow | Valid / planned | Time | Qwen tokens | Retrieval tokens | CHORD CLIP | Peak MiB | Revisions |
|---|---:|---:|---:|---:|---:|---:|---:|
| B0 · Preset | 16 / 16 | 38.2 | 0.0 | 0.0 | 13.0 | 7,660.6 | 0 |
| B1 · Qwen | 16 / 16 | 50.6 | 1,117.0 | 0.0 | 13.0 | 7,660.6 | 0 |
| B2 · Retrieval | 16 / 16 | 57.3 | 1,260.5 | 23.5 | 13.0 | 7,660.6 | 0 |
| B3 · Visual review | 16 / 16 | 92.3 | 3,854.0 | 23.5 | 13.0 | 7,660.6 | 10 |
| B4 · Best pass | 16 / 16 | 107.8 | 5,811.0 | 23.5 | 13.0 | 7,660.6 | 10 |

Revisions count extra rendered passes across all valid trials. Qwen totals include input and output for planning, review, comparison and retries. Nomic retrieval is counted separately. A dash means no measurement was available.

The 80 measured trials took 97.9 minutes in total. They used 173,913 Qwen tokens and 1,116 Nomic tokens.

CHORD used 1,040 CLIP input tokens for internal map labels, including start and end markers and excluding padding. Counts for 80 trials were reconstructed from the recorded model and tokenizer versions. These counts exclude image processing and are separate from Qwen and Nomic.

Setup and resume checks used another 756 Nomic tokens. The study archived 1 interrupted attempt before retrying. The archived logs record 1,109 Qwen tokens and 0 Nomic tokens. The comparisons exclude these attempts and setup work.

## Matched comparisons

Each difference compares the same texture and seed. Positive values mean the second method used more resources. Differences are calculated before taking the median.

| Change | Matched pairs | Change in seconds | Change in Qwen tokens |
|---|---:|---:|---:|
| B0 → B1 | 16 | +11.82 | +1,117.0 |
| B1 → B2 | 16 | +7.00 | +156.0 |
| B2 → B3 | 16 | +25.23 | +2,582.5 |
| B3 → B4 | 16 | +13.27 | +1,121.5 |

B4 chose an earlier pass on 7 of the 9 trials with multiple renders. This measures how often selection changed the result. It does not establish a visual improvement.

## Quality assessment

Human ratings are pending. Render quality cannot be ranked from export success, speed or the model’s own scores. On the original laptop, use **Lab → Study → Blind review**. Give each reviewer a unique ID. Ask reviewers to score request match, physical realism and detail preservation from 1 to 5 without showing the method.

## Protocol and limitations

- Eight held-out material requests from the local CHORD example set. Two repetitions per method use starting seeds 42 and 43. The Qwen seed increments for each call. The order was shuffled with seed 2026.
- Each trial estimates fresh maps using Ubisoft CHORD, edits a sphere and exports a matching original and edited view. No manual plan edits are used in the study.
- B0 applies fixed rules. B1 asks Qwen once. B2 adds relevant references. B3 reviews up to two revisions and keeps the last distinct pass. B4 chooses a pass using request checks and visual scores. ALL sends the entire note set without retrieval.
- The frozen reference set contains 14 shader notes and 0 approved examples. Reference preparation used 9.177 s and 738 embedding tokens outside the timed trials.
- Resuming the study required 2 additional setup checks and took 15.154 s in total. The measured trial times exclude time spent paused.
- NVIDIA GeForce RTX 4060 Laptop GPU with 8,188 MiB. Device memory was sampled every 100 ms and includes other applications. Blender 5.2.0 LTS used Cycles OptiX with 32 samples per final view.
- Review errors 0, comparison errors 0, memory incidents 0, schema errors 0, uncached reference documents during trials 0.
- The two repetitions share each input. Treat the eight textures as the independent material cases. Results describe this laptop and these prompts. The study does not establish performance inside a game.

The accompanying [trial table](trials.csv) contains measurements without source images, filenames, reviewer identities or local file paths. The [dashboard data](snapshot.json) includes model revisions and aggregate measurements.

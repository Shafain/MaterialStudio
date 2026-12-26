"""Plan or run the proposed held-out comparison. Every method gets fresh CHORD maps."""
import argparse
import csv
import json
from pathlib import Path
import random
import shutil
from statistics import median
from uuid import uuid4

from materials import sha256
from pipeline import remaster
from runtime import ROOT, chord_root, dump, load, token_usage

METHODS = ("B0", "B1", "B2")


def plan():
    examples = chord_root() / "examples"
    tests = load(ROOT / "tasks.json")
    if len(tests) != 8:
        raise ValueError("Expected eight held-out test requests.")
    exclusion = {sha256(file) for file in (ROOT/"assets").glob("*.png")}
    items, hashes = [], set()
    for i, (path, request) in enumerate(tests, 1):
        digest = sha256(examples / path)
        if digest in exclusion or digest in hashes:
            raise ValueError(f"Non-unique input or development overlap: {path}")
        hashes.add(digest)
        for repeat in range(2):
            for method in METHODS:
                items.append(dict(task=i, file=path, request=request, method=method,
                                  seed=42 + repeat, repetition=repeat + 1, sha256=digest))
    random.Random(2026).shuffle(items)
    return items


def table(file, fields, rows):
    with file.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def summarize(folder):
    rows, ratings = [], []
    for trial in load(folder / "plan.json"):
        identifier = trial["id"]
        logs = list((folder / "runs" / identifier).glob("*/metrics.json"))
        if not logs:
            continue
        if len(logs) != 1:
            raise RuntimeError(f"Ambiguous run logs for {identifier}")
        metrics = load(logs[0])
        if metrics["status"] == "running":
            continue
        row = {key: trial[key] for key in ("id", "method", "task", "repetition", "seed")}
        for name in ("valid_export", "elapsed_s", "peak_device_mib", "revisions", "schema_failures", "error"):
            row[name] = metrics.get(name)
        for stage in ("chord", "retrieval", "qwen", "blender", "bake"):
            row[stage + "_s"] = round(sum(m["seconds"] for m in metrics["stages"]
                                         if m["name"].startswith(stage)), 3)
        row.update(token_usage(metrics))
        row["render_failed"] = any(m["name"].startswith("blender") and m["status"] == "failed"
                                   for m in metrics["stages"])
        row["oom"] = any(t in str(row["error"]).lower() for t in ("out of memory", "outofmemory", "cuda_error_out_of_memory"))
        rows.append(row)
        if row["valid_export"]:
            blind = folder / "review" / identifier
            blind.mkdir(parents=True, exist_ok=True)
            for source, target in [("source.png", "texture.png"), ("export/preview.png", "render.png")]:
                shutil.copyfile(logs[0].parent / source, blind / target)
            ratings.append({"id": identifier, "requested_edit": trial["request"]})
    if rows:
        table(folder / "runs.csv", list(rows[0]), rows)
    if ratings:
        # Keep blank forms separate from any filled-in responses.
        fields = ["id", "requested_edit", "instruction_1_5", "plausibility_1_5", "detail_1_5", "comment"]
        table(folder / "review" / "blank_ratings.csv", fields, ratings)
    result = {}
    for method in METHODS:
        subset = [r for r in rows if r["method"] == method]
        valid = [r for r in subset if r["valid_export"]]
        if not subset:
            continue
        peak = [r["peak_device_mib"] for r in subset if r["peak_device_mib"] is not None]
        usage = [r["total_tokens"] for r in valid if r["total_tokens"] is not None]
        embedded = [r["embedding_input_tokens"] for r in valid if r["embedding_input_tokens"] is not None]
        result[method] = {"attempts": len(subset), "valid_exports": len(valid),
                          "valid_rate": len(valid) / len(subset),
                          "median_success_s": median(r["elapsed_s"] for r in valid) if valid else None,
                          "median_qwen_tokens_per_success": median(usage) if usage else None,
                          "median_embedding_tokens_per_success": median(embedded) if embedded else None,
                          "successes_with_qwen_counts": len(usage),
                          "successes_with_embedding_counts": len(embedded),
                          "highest_device_mib": max(peak, default=None),
                          "oom_failures": sum(r["oom"] for r in subset),
                          "render_failures": sum(r["render_failed"] for r in subset),
                          "schema_failures": sum(r["schema_failures"] for r in subset)}
    dump(folder / "summary.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--run", action="store_true", help="Launch all 48 runs in a new study folder.")
    mode.add_argument("--summarize", type=Path, help="Rebuild tables for a study folder.")
    args = parser.parse_args()
    if args.summarize:
        print(json.dumps(summarize(args.summarize), indent=2))
        return
    trials = plan()
    print(f"{len(trials)} planned runs. 8 held-out inputs, 3 methods, 2 repetitions.")
    if not args.run:
        print("Inputs checked. Use --run to launch the study.")
        return
    execute(print)


def execute(progress=print):
    trials = plan()
    folder = ROOT / "evaluation" / uuid4().hex[:10]
    folder.mkdir(parents=True)
    for trial in trials:
        trial["id"] = uuid4().hex[:10]
    dump(folder / "plan.json", trials)
    progress(f"Study folder {folder}")
    for index, trial in enumerate(trials, 1):
        file = chord_root() / "examples" / trial["file"]
        if sha256(file) != trial["sha256"]:
            raise RuntimeError(f"Input changed: {file}")
        progress(f"Study · {index}/{len(trials)} · {trial['method']} · {trial['file']}")
        destination = folder / "runs" / trial["id"]
        try:
            remaster(file, trial["request"], trial["method"], out=destination, seed=trial["seed"],
                     progress=lambda text: progress(f"{index}/{len(trials)} · {text}"))
        except Exception as exc:
            if not list(destination.glob("*/metrics.json")):
                raise
            progress(f"Recorded failed run · {exc}")
    result = summarize(folder)
    progress(json.dumps(result,indent=2))
    return result


if __name__ == "__main__":
    main()

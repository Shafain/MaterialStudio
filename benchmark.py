"""Plan or run the proposed held-out comparison. Every method gets fresh CHORD maps."""
import argparse
import csv
import json
from pathlib import Path
import random
import shutil
from statistics import median, mean
from time import perf_counter
import re
import advisor
from tempfile import TemporaryDirectory
from uuid import uuid4

import references
import workflows
from materials import sha256, prepare_input
from pipeline import remaster
from runtime import exclusive_gpu, ROOT, chord_root, dump, load, token_usage

METHODS = workflows.STUDY
PROFILES = {"full": METHODS, "compact": ("B0","B1","B4"), "notes": ("B2","ALL")}


def plan(profile="full"):
    examples = chord_root() / "examples"
    tests = load(ROOT / "tasks.json")
    if len(tests) != 8:
        raise ValueError("Expected eight held-out test requests.")
    exclusion = {references.texture_key(file) for file in (ROOT/"assets").glob("*.png")}
    items, hashes = [], set()
    for i, (path, request) in enumerate(tests, 1):
        digest = sha256(examples / path)
        with TemporaryDirectory() as folder:
            prepared = Path(folder)/"source.png"
            prepare_input(examples/path, prepared)
            pixels = references.texture_key(prepared)
        if pixels in exclusion or pixels in hashes:
            raise ValueError(f"Non-unique input or development overlap: {path}")
        hashes.add(pixels)
        for repeat in range(2):
            for method in PROFILES[profile]:
                items.append(dict(task=i, file=path, request=request, method=method,texture=pixels,
                                  seed=42 + repeat, repetition=repeat + 1, sha256=digest))
                if method=="B0":
                    items[-1]["baseline"]="chord_only"
    random.Random(2026).shuffle(items)
    return items


def table(file, fields, rows):
    with file.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def logs_for(folder, trial):
    paths = sorted((folder/"runs"/trial["id"]).glob("*/metrics.json"))
    if len(paths)>1:
        raise RuntimeError(f"Ambiguous run logs for {trial['id']}")
    return paths[0] if paths else None


def chord_summary(valid):
    counts = [r["chord_input_tokens"] for r in valid if r["chord_input_tokens"] is not None]
    return {"median_chord_tokens_per_success":median(counts) if counts else None,
            "reconstructed_chord_counts":sum(r["chord_token_source"]=="reconstructed" for r in valid),
            "successes_with_chord_counts":len(counts)}


def summarize(folder, *, publish=True):
    """Include pending jobs in completion statistics. Never overwrite a reviewer file."""
    trials = load(folder/"plan.json")
    rows, ratings = [], []
    for trial in trials:
        identifier = trial["id"]
        log = logs_for(folder,trial)
        if not log:
            continue
        metrics = load(log)
        if metrics["status"] == "running":
            continue
        row = {key: trial[key] for key in ("id","method","task","repetition","seed")}
        for name in ("status","workflow_version","valid_export","elapsed_s","peak_device_mib","revisions","schema_failures",
                     "selected_pass","stop_reason","selection_reason","comparison_error","review_error",
                     "cached_documents","uncached_documents","error"):
            row[name] = metrics.get(name)
        row["workflow"] = workflows.label(metrics)
        row["tie_break"] = (metrics.get("tie_break") or {}).get("result")
        row["notes_supplied"] = len(metrics.get("retrieved", []))
        row["examples_supplied"] = len(metrics.get("examples", []))
        row["validated_adjustments"] = sum(len(t.get("adjustments", [])) for t in metrics.get("turns",[]))
        row["earlier_pass_selected"] = bool(row["selected_pass"] and row["selected_pass"] < len(metrics.get("passes",[])))
        for stage in ("chord", "retrieval", "qwen", "blender", "bake"):
            row[stage + "_s"] = round(sum(m.get("seconds",0) for m in metrics["stages"]
                                         if m["name"].startswith(stage)), 3)
        row.update(token_usage(metrics))
        row["render_failed"] = any(m["name"].startswith("blender") and m["status"] == "failed"
                                   for m in metrics["stages"])
        incidents = " ".join(str(row[k]) for k in ("error","review_error","comparison_error")).lower()
        row["oom"] = any(t in incidents for t in ("out of memory","outofmemory","cuda_error_out_of_memory"))
        for k,v in metrics.get("material",{}).items():
            row[k]=v
        rows.append(row)
        if publish and row["valid_export"]:
            blind = folder/"review"/identifier
            blind.mkdir(parents=True,exist_ok=True)
            for source, target in [("source.png","texture.png"),("export/preview.png","render.png")]:
                dest=blind/target
                if not dest.is_file():
                    shutil.copyfile(log.parent/source,dest)
            ratings.append({"id":identifier,"requested_edit":trial["request"]})
    if publish and rows:
        table(folder/"runs.csv",list(dict.fromkeys(k for r in rows for k in r)),rows)
    if ratings:
        template = folder/"review"/"blank_ratings.csv"
        # A partial run may have a smaller template. Give new rows a new template.
        if template.exists():
            with template.open(encoding="utf-8-sig", newline="") as f:
                existing = {r.get("id") for r in csv.DictReader(f)}
            if existing != {r["id"] for r in ratings}:
                template = template.with_name(f"blank_ratings_{len(ratings)}.csv")
        if not template.exists():
            table(template, RATING_FIELDS, ratings)
    result = {}
    for method in sorted({r["method"] for r in trials}):
        planned = sum(r["method"]==method for r in trials)
        subset = [r for r in rows if r["method"]==method]
        valid = [r for r in subset if r["valid_export"]]
        def middle(name):
            values=[r[name] for r in valid if r[name] is not None]
            return round(median(values),3) if values else None
        peak = [r["peak_device_mib"] for r in subset if r["peak_device_mib"] is not None]
        pending_method=next(t for t in trials if t["method"]==method)
        result[method] = {
            "workflow": subset[0]["workflow"] if subset else workflows.label(dict(pending_method,
                workflow_version=workflows.VERSION,baseline=pending_method.get("baseline","scripted"))),
            "planned":planned, "attempts":len(subset), "pending":planned-len(subset),
            "failed":len(subset)-len(valid), "valid_exports":len(valid),
            "valid_rate":len(valid)/len(subset) if subset else None,
            "completion_rate":len(subset)/planned, "valid_share_of_plan":len(valid)/planned,
            "earlier_passes_selected":sum(r["earlier_pass_selected"] for r in valid),
            "comparison_failures":sum(bool(r["comparison_error"]) for r in subset),
            "review_failures":sum(bool(r["review_error"]) for r in subset),
            "with_retrieved_examples":sum(r["examples_supplied"]>0 for r in valid),
            "median_success_s":middle("elapsed_s"), "median_qwen_tokens_per_success":middle("total_tokens"),
            "median_embedding_tokens_per_success":middle("embedding_input_tokens"),
            **chord_summary(valid),
            "median_chord_s":middle("chord_s"), "median_retrieval_s":middle("retrieval_s"),
            "median_blender_s":middle("blender_s"), "median_qwen_s":middle("qwen_s"),
            "successes_with_qwen_counts":sum(r["total_tokens"] is not None for r in valid),
            "successes_with_embedding_counts":sum(r["embedding_input_tokens"] is not None for r in valid),
            "highest_device_mib":max(peak,default=None),
            "oom_failures":sum(r["oom"] and not r["valid_export"] for r in subset),
            "oom_incidents":sum(r["oom"] for r in subset),
            "render_failures":sum(r["render_failed"] for r in subset),
            "schema_failures":sum(r["schema_failures"] or 0 for r in subset),
            "corrections":sum(r["revisions"] or 0 for r in valid),
            "cache_misses":sum(r["uncached_documents"] or 0 for r in subset)}
    dump(folder/"summary.json",result)
    return result


RATING_FIELDS = ["id","requested_edit","instruction_1_5","plausibility_1_5","detail_1_5","comment"]
RUBRIC = RATING_FIELDS[2:5]


def rating_records(folder, reviewer):
    if not re.fullmatch(r"[a-zA-Z0-9_-]{1,32}",reviewer):
        raise ValueError("Use a short reviewer ID with letters, numbers, underscores or hyphens.")
    path=folder/"ratings"/(reviewer+".csv")
    if not path.exists():
        return {}
    with path.open(encoding="utf-8-sig",newline="") as f:
        reader=csv.DictReader(f)
        if reader.fieldnames!=RATING_FIELDS:
            raise ValueError("This reviewer file has a different format. Use a new reviewer ID.")
        records={}
        for row in reader:
            key=row.get("id")
            if not key or key in records or None in row:
                raise ValueError("This reviewer file has invalid or duplicate rows. Use a new reviewer ID.")
            records[key]=row
        return records


def complete_scores(row):
    return all(row.get(k) in ("1","2","3","4","5") for k in RUBRIC)


def rated_rows(folder, reviewer):
    return {k:r for k,r in rating_records(folder,reviewer).items() if complete_scores(r)}


def human_summary(folder):
    """Average raters within a trial before averaging trials within a method."""
    methods={t["id"]:t["method"] for t in load(folder/"plan.json")}
    by_id={}
    reviewers=0
    for file in (folder/"ratings").glob("*.csv"):
        if not re.fullmatch(r"[a-zA-Z0-9_-]{1,32}",file.stem):
            continue
        try:
            entries=rated_rows(folder,file.stem)
        except (ValueError, OSError, KeyError,csv.Error):
            continue
        used=False
        for key,row in entries.items():
            if key in methods and (folder/"review"/key/"render.png").is_file():
                by_id.setdefault(key,[]).append([int(row[v]) for v in RUBRIC])
                used=True
        reviewers+=int(used)
    result={}
    for method in sorted(set(methods.values())):
        data=[scores for k,scores in by_id.items() if methods[k]==method]
        if data:
            result[method]={"rated":len(data),"scores":[round(mean(mean(v[i] for v in trial) for trial in data),2)
                                                       for i in range(3)]}
    return {"reviewers":reviewers,"trials":len(by_id),"methods":result}


def next_rating(folder, reviewer, answer=None):
    reviewer=reviewer.strip().lower()
    records=rating_records(folder,reviewer)
    rows={k:r for k,r in records.items() if complete_scores(r)}
    trials={t["id"]:t["request"] for t in load(folder/"plan.json")
            if (folder/"review"/t["id"]/"render.png").is_file()}
    if answer:
        key=answer.get("id")
        scores=answer.get("scores",[])
        if key not in trials or key in rows or len(scores)!=3 or any(type(n)!=int or n not in range(1,6) for n in scores):
            raise ValueError("Choose three scores from 1 to 5 for an unrated image.")
        rows[key]=dict(id=key,requested_edit=trials[key],comment=records.get(key,{}).get("comment",""),
                       **dict(zip(RUBRIC,scores)))
        records[key]=rows[key]
        directory=folder/"ratings"
        directory.mkdir(exist_ok=True)
        path=directory/(reviewer+".csv")
        temp=path.with_suffix(".tmp")
        table(temp,RATING_FIELDS,records.values())
        temp.replace(path)
    keys=list(trials)
    random.Random(reviewer).shuffle(keys)
    key=next((k for k in keys if k not in rows),None)
    data={"done":len(set(rows)&set(trials)),"total":len(trials),"id":key}
    if key:
        root=folder/"review"/key
        data.update(prompt=trials[key],texture=(root/"texture.png").as_uri(),render=(root/"render.png").as_uri())
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    parser.add_argument("--profile", choices=PROFILES, default="full", help="Choose a study design.")
    mode.add_argument("--run", action="store_true", help="Launch the selected study in a new folder.")
    mode.add_argument("--summarize", type=Path, help="Rebuild tables for a study folder.")
    mode.add_argument("--resume",help="Continue an interrupted or paused study by ID.")
    args = parser.parse_args()
    if args.resume:
        execute(print,resume=args.resume)
        return
    if args.summarize:
        print(json.dumps(summarize(args.summarize), indent=2))
        return
    trials = plan(args.profile)
    print(f"{len(trials)} planned runs. 8 held-out inputs, {len(PROFILES[args.profile])} methods, 2 repetitions.")
    if not args.run:
        print("Inputs checked. Use --run to launch the study.")
        return
    execute(print,args.profile)


def study_corpus(trials, profile):
    snapshot = references.corpus({t["texture"] for t in trials})
    if profile == "notes":
        # Compare rule selection alone with sending the entire rulebook.
        snapshot["examples"] = []
    if snapshot["examples"]:
        # A JPEG re-encode or resized copy changes both file and pixel hashes.
        # Check the local source without including any extra pixels in the snapshot.
        samples=[]
        for path in sorted({t["file"] for t in trials if "file" in t}):
            with TemporaryDirectory() as temp:
                prepared=Path(temp)/"prepared.png"
                prepare_input(chord_root()/"examples"/path,prepared)
                samples.append(references.source_sample(prepared))
        kept=[]
        for row in snapshot["examples"]:
            sample=references.source_sample(references.EXAMPLES/row["id"]/"source.png")
            if not any(references.resembles(sample,test) for test in samples):
                kept.append(row)
        snapshot["examples"]=kept
    return snapshot


def warm_vectors(snapshot):
    docs=[references.document_text(r) for r in snapshot["rules"]]
    docs.extend(r["category"]+". "+r["caption"] for r in snapshot["examples"])
    start=perf_counter()
    with exclusive_gpu():
        prep={"models":advisor.ensure_models(True)}
        if docs:
            references.vector_scores("material reference preparation",docs,prep)
    prep["elapsed_s"]=round(perf_counter()-start,3)
    return prep


def study_folder(key):
    root=ROOT/"evaluation"
    if not re.fullmatch(r"[a-f0-9]{10}",key) or (root/key).resolve().parent!=root.resolve():
        raise ValueError("Unknown study.")
    return root/key


def execute(progress=print, profile="full", resume=None, stop=None):
    """Freeze the input plan, resume unfinished jobs and keep completed logs unchanged."""
    if resume:
        folder=study_folder(resume)
        trials=load(folder/"plan.json")
        snapshot=load(folder/"references.json")
        profile=load(folder/"state.json")["profile"]
    else:
        trials=plan(profile)
        snapshot=study_corpus(trials,profile)
        folder=ROOT/"evaluation"/uuid4().hex[:10]
        folder.mkdir(parents=True)
        for trial in trials:
            trial["id"]=uuid4().hex[:10]
        dump(folder/"plan.json",trials)
        dump(folder/"references.json",snapshot)
    progress(f"Study folder {folder}")
    # Only one runner may own a study, including between trials.
    import msvcrt
    with (folder/".study.lock").open("a+b") as handle:
        handle.seek(0)
        try:
            msvcrt.locking(handle.fileno(),msvcrt.LK_NBLCK,1)
        except OSError as exc:
            raise RuntimeError("This study is already running.") from exc
        state={"key":folder.name,"profile":profile,"status":"running","planned":len(trials)}
        dump(folder/"state.json",state)
        try:
            summarize(folder,publish=False)
            progress("Preparing reference vectors outside the timed trials")
            prep=warm_vectors(snapshot)
            if not (folder/"preparation.json").exists():
                dump(folder/"preparation.json",prep)
            else:
                if load(folder/"preparation.json")["models"]!=prep["models"]:
                    raise RuntimeError("The original study used different model versions.")
                # Keep cold setup and each resume outside all timed trial totals.
                history=folder/"resume_costs.json"
                previous=load(history) if history.is_file() else []
                dump(history,previous+[prep])
                state["resumes"]=len(previous)+1
            state["preparation"]=load(folder/"preparation.json")
            for index,trial in enumerate(trials,1):
                if (stop and stop()) or (folder/"pause.request").exists():
                    state["status"]="paused"
                    (folder/"pause.request").unlink(missing_ok=True)
                    break
                file=chord_root()/"examples"/trial["file"]
                if sha256(file)!=trial["sha256"]:
                    raise RuntimeError(f"Input changed: {file.name}")
                log=logs_for(folder,trial)
                if log and load(log).get("status")!="running":
                    continue
                destination=folder/"runs"/trial["id"]
                if log:
                    # Keep interrupted work for inspection without counting it twice.
                    archived=folder/"interrupted"/trial["id"]
                    archived.mkdir(parents=True,exist_ok=True)
                    log.parent.rename(archived/log.parent.name)
                state.update(index=index,method=trial["method"],task=trial["task"])
                dump(folder/"state.json",state)
                progress(f"Study · {index}/{len(trials)} · {trial['method']} · {trial['file']}")
                try:
                    remaster(file,trial["request"],trial["method"],out=destination,seed=trial["seed"],
                             legacy_b0=trial["method"]=="B0" and trial.get("baseline","scripted")=="scripted",
                             snapshot=snapshot,progress=lambda text:progress(f"{index}/{len(trials)} · {text}"))
                except Exception as exc:
                    if not logs_for(folder,trial):
                        raise
                    progress(f"Recorded failed run · {exc}")
                result=summarize(folder,publish=False)
            else:
                state["status"]="complete"
            result=summarize(folder)
            progress(f"Study {state['status']} · {sum(r['valid_exports'] for r in result.values())} valid exports")
            return result
        except BaseException as exc:
            state.update(status="interrupted",error=str(exc)[:450])
            raise
        finally:
            dump(folder/"state.json",state)


if __name__ == "__main__":
    main()

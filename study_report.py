"""Verify a completed local study and export de-identified measurements for the course."""
from argparse import ArgumentParser
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
import csv
import json

from PIL import Image

import benchmark
from materials import MAPS
from runtime import ROOT, blender_path, dump, load, subprocess_log, token_usage

RESULT_FILES=("study.md","trials.csv","snapshot.json")
# No reviewer IDs, paths, free text from model replies, or source image data.
FIELDS=("method","task","seed","valid_export","elapsed_s","peak_device_mib","chord_s",
        "retrieval_s","qwen_s","blender_s","bake_s","input_tokens","output_tokens","total_tokens",
        "embedding_input_tokens","chord_input_tokens","chord_token_source","qwen_calls","notes_supplied","examples_supplied","uncached_documents",
        "revisions","selected_pass","earlier_pass_selected","schema_failures","oom","render_failed",
        "roughness","metalness","normal_strength","color_gain","height","coat_weight","coat_roughness")
METHODS={"B0":"Preset","B1":"Qwen","B2":"Retrieval","B3":"Visual review","B4":"Best pass","ALL":"All notes"}


def require(condition,reason):
    if not condition:
        raise ValueError(reason)


def verify_scene_set(paths,folder):
    """Blender reopens every successful .blend with file scripts disabled."""
    if not paths:
        return 0
    with TemporaryDirectory(dir=folder) as td:
        manifest=Path(td)/"scenes.json"
        dump(manifest,{key:str(path) for key,path in paths.items()})
        subprocess_log([blender_path(),"--background","--factory-startup","--disable-autoexec",
                        "--python-exit-code","1","--python",ROOT/"check_scenes.py","--",manifest],
                       folder/"check-scenes.log",1200)
        checked=load(manifest.with_suffix(".checked"))
        require(checked==dict.fromkeys(paths,True),"Scene validation failed. See check-scenes.log.")
    return len(paths)


def read_verified(folder, profile):
    plan=load(folder/"plan.json")
    with (folder/"runs.csv").open(encoding="utf-8-sig",newline="") as stream:
        rows=list(csv.DictReader(stream))
    expected={(m,str(t),str(seed)) for m in benchmark.PROFILES[profile] for t in range(1,9) for seed in (42,43)}
    actual={(r["method"],r["task"],r["seed"]) for r in rows}
    require(actual==expected and len(rows)==len(plan)==len(expected),"Unbalanced or unfinished study")
    by_id={t["id"]:t for t in plan}
    paths={}
    observed={}
    for r in rows:
        key=r["id"]
        trial=by_id[key]
        log=benchmark.logs_for(folder,trial)
        record=load(log)
        # Historical trial tables predate the CLIP counter. Keep the raw logs intact.
        counts=token_usage(record)
        for name in ("chord_input_tokens","chord_token_source"):
            r[name]=counts[name]
        require(record["method"]==r["method"]==trial["method"] and record["seed"]==trial["seed"]==int(r["seed"])
                and int(r["task"])==trial["task"] and record["status"]==r["status"],"Mismatched trial "+key)
        require(record["valid_export"]==(r["valid_export"]=="True"),"Incorrect export flag "+key)
        if r["valid_export"]!="True":
            continue
        out=log.parent/"export"
        paths[key]=out/"material.blend"
        observed.setdefault("hardware",record["hardware"])
        observed.setdefault("render",record["render"])
        observed.setdefault("chord",record["chord"])
        settings=load(out/"settings.json")
        require(settings["material"]==record["material"],"Export differs from measured values "+key)
        require(any(s["name"]=="chord" and s["status"]=="ok" for s in record["stages"]),
                "Trial did not run a fresh CHORD stage "+key)
        require(record["render"]["packed"] and record["render"]["samples"]==32,"Unexpected render setup")
        require(paths[key].stat().st_size>0,"Empty scene "+key)
        for name in MAPS:
            with Image.open(out/"maps"/(name+".png")) as im:
                require(list(im.size)==settings["maps"]["pixels"],"Wrong map dimensions "+key)
                if name=="height":
                    require(im.mode=="I;16","Height map is not 16-bit")
                im.verify()
        for name in ("preview.png","comparison.png","before.png"):
            with Image.open(out/name) as im:
                im.verify()
    return rows, paths, observed


def paired(rows,left,right,metric):
    pairs={}
    for r in rows:
        if r["valid_export"]=="True" and r.get(metric):
            pairs.setdefault((r["task"],r["seed"]),{})[r["method"]]=float(r[metric])
    deltas=[item[right]-item[left] for item in pairs.values() if left in item and right in item]
    return len(deltas),median(deltas) if deltas else None


def show(v,places=1):
    return "—" if v is None else f"{v:,.{places}f}"


def resource_totals(rows,setup,interruptions):
    """Keep out-of-trial work separate from the measurements used in comparisons."""
    def add(values):
        items=list(values)
        if any(value is None or value=="" for value in items):
            return None
        return sum(int(value) for value in items)
    return dict(
        trial_seconds=round(sum(float(r["elapsed_s"]) for r in rows),3),
        trial_qwen=add(r["total_tokens"] for r in rows),
        trial_nomic=add(r["embedding_input_tokens"] for r in rows),
        trial_chord=add(r.get("chord_input_tokens") for r in rows),
        reconstructed_chord_counts=sum(r.get("chord_token_source")=="reconstructed" for r in rows),
        setup_nomic=add(job.get("embedding_input_tokens") for job in setup),
        interrupted_attempts=len(interruptions),
        interrupted_qwen=add(token_usage(r)["total_tokens"] for r in interruptions),
        interrupted_nomic=add(token_usage(r)["embedding_input_tokens"] for r in interruptions),
        interrupted_chord=add(token_usage(r)["chord_input_tokens"] for r in interruptions))


def report(folder,output):
    state=load(folder/"state.json")
    require(state["status"]=="complete","Finish the study before generating a report.")
    summary=load(folder/"summary.json")
    raw_b0=summary.get("B0",{}).get("workflow")=="B0 · CHORD only"
    require(all(not r["pending"] for r in summary.values()),"Pending trials remain")
    rows,paths,observed=read_verified(folder,state["profile"])
    for method, group in summary.items():
        group.update(benchmark.chord_summary([r for r in rows if r["method"]==method and r["valid_export"]=="True"]))
    total=verify_scene_set(paths,folder)
    require(total==sum(v["valid_exports"] for v in summary.values()),"The summary and exports disagree.")
    require(total>0,"There are no valid exports to summarize.")
    prep=load(folder/"preparation.json")
    resumes=load(folder/"resume_costs.json") if (folder/"resume_costs.json").is_file() else []
    interruptions=[load(p) for p in (folder/"interrupted").glob("*/*/metrics.json")]
    usage=resource_totals(rows,[prep,*resumes],interruptions)
    previous=load(folder/"references.json")
    ratings=benchmark.human_summary(folder)
    ns=len(rows)
    hardware=observed["hardware"]
    render=observed["render"]
    lines=[
        "# Material Studio study",
        "",
        f"**{total} of {ns} trials produced verified Blender exports.** "
        f"Blender reopened all {total} successful files. Each contained the original and edited objects, "
        "a camera, connected shader nodes and six packed images. The five exported PNG maps and three rendered views per trial also passed file checks.",
        "",
        "## Results by workflow",
        "",
        "Times and token counts are medians per valid export. Peak memory is the maximum device-wide reading during that workflow. All times are in seconds.",
        "",
        "| Workflow | Valid / planned | Time | Qwen tokens | Retrieval tokens | CHORD CLIP | Peak MiB | Revisions |",
        "|---|---:|---:|---:|---:|---:|---:|---:|"
    ]
    for k,r in summary.items():
        label="CHORD only" if k=="B0" and raw_b0 else METHODS[k]
        lines.append(f"| {k} · {label} | {r['valid_exports']} / {r['planned']} | {show(r['median_success_s'])} | "
                     f"{show(r['median_qwen_tokens_per_success'])} | {show(r['median_embedding_tokens_per_success'])} | "
                     f"{show(r['median_chord_tokens_per_success'])} | {show(r['highest_device_mib'])} | {r['corrections']} |")
    lines += ["","Revisions count extra rendered passes across all valid trials. Qwen totals include input and output for planning, review, comparison and retries. Nomic retrieval is counted separately. A dash means no measurement was available.",
              "",
              f"The {ns} measured trials took {show(usage['trial_seconds']/60)} minutes in total. "
              f"They used {show(usage['trial_qwen'],0)} Qwen tokens and {show(usage['trial_nomic'],0)} Nomic tokens.",
              "",
              f"CHORD used {show(usage['trial_chord'],0)} CLIP input tokens for internal map labels, including start and end markers and excluding padding. "
              f"Counts for {usage['reconstructed_chord_counts']} trials were reconstructed from the recorded model and tokenizer versions. These counts exclude image processing and are separate from Qwen and Nomic.",
              "",
              f"Setup and resume checks used another {show(usage['setup_nomic'],0)} Nomic tokens. "
              f"The study archived {len(interruptions)} interrupted attempt"+("" if len(interruptions)==1 else "s")+
              f" before retrying. The archived logs record {show(usage['interrupted_qwen'],0)} Qwen tokens and "
              f"{show(usage['interrupted_nomic'],0)} Nomic tokens. The comparisons exclude these attempts and setup work.",
              "","## Matched comparisons","",
              "Each difference compares the same texture and seed. Positive values mean the second method used more resources. Differences are calculated before taking the median.",
              "","| Change | Matched pairs | Change in seconds | Change in Qwen tokens |","|---|---:|---:|---:|"]
    for first,second in zip(summary,list(summary)[1:]):
        n,delta=paired(rows,first,second,"elapsed_s")
        count,change=paired(rows,first,second,"total_tokens")
        dc=f"{delta:+.2f}" if n else "—"
        tokens=f"{change:+,.1f}" if count else "—"
        if count!=n:
            tokens+=f" ({count} pairs)"
        lines.append(f"| {first} → {second} | {n} | {dc} | {tokens} |")
    if "B4" in summary:
        multi=sum(r["method"]=="B4" and r["valid_export"]=="True" and int(r["revisions"] or 0)>0 for r in rows)
        earlier=summary["B4"]["earlier_passes_selected"]
        lines+=["",f"B4 chose an earlier pass on {earlier} of the {multi} trials with multiple renders. "
                    "This measures how often selection changed the result. It does not establish a visual improvement."]
    lines += ["","## Quality assessment",""]
    if ratings["trials"]:
        lines+=[f"{ratings['reviewers']} reviewers rated {ratings['trials']} of {total} images. Each image contributes one mean across its reviewers.",
                "","| Method | Images | Request match / 5 | Realism / 5 | Detail / 5 |","|---|---:|---:|---:|---:|"]
        for k,r in ratings["methods"].items():
            lines.append(f"| {k} | {r['rated']} | "+" | ".join(show(v,2) for v in r["scores"])+" |")
    else:
        lines+=["Human ratings are pending. Render quality cannot be ranked from export success, speed or the model’s own scores. "
                "On the original laptop, use **Lab → Study → Blind review**. Give each reviewer a unique ID. "
                "Ask reviewers to score request match, physical realism and detail preservation from 1 to 5 without showing the method."]
    incident=lambda k:sum(r[k] for r in summary.values())
    lines+=["","## Protocol and limitations","",
            "- Eight held-out material requests from the local CHORD example set. Two repetitions per method use starting seeds 42 and 43. The Qwen seed increments for each call. The order was shuffled with seed 2026.",
            "- Each trial estimates fresh maps using Ubisoft CHORD, edits a sphere and exports a matching original and edited view. No manual plan edits are used in the study.",
            "- "+(("B0 uses CHORD maps without prompt edits. " if raw_b0 else "B0 applies fixed rules. ") if "B0" in summary else "")+
            "B1 asks Qwen once. B2 adds relevant references. B3 reviews up to two revisions and keeps the last distinct pass. B4 chooses a pass using request checks and visual scores. ALL sends the entire note set without retrieval.",
            f"- The frozen reference set contains {len(previous['rules'])} shader notes and {len(previous['examples'])} approved examples. Reference preparation used {show(prep['elapsed_s'],3)} s and {show(prep['embedding_input_tokens'],0)} embedding tokens outside the timed trials.",
            f"- Resuming the study required {len(resumes)} additional setup checks and took {show(sum(x['elapsed_s'] for x in resumes),3)} s in total. The measured trial times exclude time spent paused.",
            f"- {hardware['gpu']} with {hardware['total_mib']:,} MiB. Device memory was sampled every 100 ms and includes other applications. Blender {render['blender']} used {render['backend']} with {render['samples']} samples per final view.",
            f"- Review errors {incident('review_failures')}, comparison errors {incident('comparison_failures')}, memory incidents {incident('oom_incidents')}, schema errors {incident('schema_failures')}, uncached reference documents during trials {incident('cache_misses')}.",
            "- The two repetitions share each input. Treat the eight textures as the independent material cases. Results describe this laptop and these prompts. The study does not establish performance inside a game.",
            "","The accompanying [trial table](trials.csv) contains measurements without source images, filenames, reviewer identities or local file paths. The [dashboard data](snapshot.json) includes model revisions and aggregate measurements."]
    snapshot=dict(usage=usage,origin=state["key"],profile=state["profile"],planned=ns,preparation=prep,summary=summary,ratings=ratings,
                  verified_scenes=total,resume_setup=resumes,chord_revision=observed["chord"]["checkpoint_revision"],
                  blender=render["blender"],gpu=hardware["gpu"])
    output.mkdir(parents=True,exist_ok=True)
    (output/"study.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    benchmark.table(output/"trials.csv",FIELDS,sorted(rows,key=lambda r:(r["task"],r["seed"],r["method"])))
    dump(output/"snapshot.json",snapshot)
    return output/"study.md"


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("study",help="Ten-character ID from Lab → Study")
    parser.add_argument("--course",action="store_true",help="Replace the verified results included by pack.py")
    args=parser.parse_args()
    folder=benchmark.study_folder(args.study)
    print(report(folder,ROOT/"results" if args.course else folder/"report"))

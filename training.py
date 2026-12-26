"""Approved local examples and optional LoRA. No learning occurs during editing."""
from __future__ import annotations

import os
import json
from datetime import datetime
from hashlib import sha256
from pathlib import Path
from uuid import uuid4

from projects import DATA, ROOT, Surface, raw_means
from materials import sha256 as fingerprint
from runtime import dump, load, subprocess_log, exclusive_gpu

EXAMPLES = DATA / "examples"
ADAPTERS = DATA / "training"
CHECKPOINT = "Qwen/Qwen3.5-2B"


def interpreter():
    paths = [ROOT/".training/Scripts/python.exe"]
    if os.getenv("MATERIAL_TRAIN_PYTHON"):
        paths.insert(0,Path(os.environ["MATERIAL_TRAIN_PYTHON"]))
    return next((p for p in paths if p.is_file() and
                 (p.parent.parent/"Lib/site-packages/peft").is_dir()),None)


def inputs(p, caption):
    r,m = raw_means(p.raw)
    return {"instruction":caption, "estimated_roughness":round(r,3), "estimated_metalness":round(m,3),
            "roughness_mode":p.rough, "metalness_mode":p.metal}


def approve(p,caption):
    caption=caption.strip()
    if not caption or len(caption)>800:
        raise ValueError("Describe the result in 1–800 characters before approving it.")
    if not p.available():
        raise ValueError("Generate the material maps before approving a training example.")
    record={"texture":fingerprint(p.source), "input":inputs(p,caption)}
    # Approving the same instruction again replaces the target, avoiding duplicate labels.
    key=sha256(json.dumps(record,sort_keys=True).encode()).hexdigest()
    version=p.stack[p.at]
    record.update(output=p.surface.model_dump(), initial=Surface.values(version.base).model_dump(),
                  ai=version.ai, project=p.name, source_run=version.job)
    EXAMPLES.mkdir(exist_ok=True,parents=True)
    dump(EXAMPLES/(key+".json"),record)


def records():
    rows=[]
    for f in sorted(EXAMPLES.glob("*.json")):
        row=load(f)
        Surface.model_validate(row["output"])
        rows.append(row)
    return rows


def split(rows):
    keys=sorted({r["texture"] for r in rows})
    if len(keys)<2:
        raise ValueError("Approve examples on two or more different textures so validation can use a separate texture.")
    test=set(keys[:max(1,round(.2*len(keys)))])
    return {"train":[r for r in rows if r["texture"] not in test],
            "validation":[r for r in rows if r["texture"] in test]}


def adapters():
    return sorted((p.name for p in ADAPTERS.glob("run-*") if (p/"loss.json").is_file()
                   and (p/"adapter/adapter_model.safetensors").is_file()),reverse=True)


def activate(name):
    if name and name not in adapters():
        raise ValueError("This adapter is unavailable.")
    ADAPTERS.mkdir(parents=True,exist_ok=True)
    dump(ADAPTERS/"selected.json",{"name":name})


def status():
    models=adapters()
    file=ADAPTERS/"selected.json"
    name=load(file)["name"] if file.is_file() else ""
    if name not in models:
        name=""
    loss=load(ADAPTERS/(name or models[0])/"loss.json") if models else []
    try:
        rows=records()
        n=len({row["texture"] for row in rows})
        ready=n>=2 and bool(interpreter())
        if not interpreter():
            message="Run setup-training.cmd to install the optional training environment."
        elif n<2:
            message="Approve examples on at least two different textures for a separate validation set."
        else:
            validation=split(rows)["validation"]
            message=f"{len(rows)-len(validation)} training · {len(validation)} held out by texture · 3 epochs"
    except (OSError,ValueError,KeyError,TypeError):
        message="Check the approved examples folder for unreadable JSON."
        rows=[]; n=0; ready=False
    return dict(count=len(rows),textures=n,ready=ready,adapters=models,active=name,loss=loss,message=message)


def launch(folder,mode,timeout):
    exe=interpreter()
    if not exe:
        raise RuntimeError("Run setup-training.cmd before using adapters.")
    subprocess_log([exe,"-B",ROOT/"train_worker.py",mode,folder],folder/"worker.log",timeout)


def train(progress=print):
    with exclusive_gpu():
        dataset=split(records())
        path=ADAPTERS/(datetime.now().strftime("run-%Y%m%d-%H%M%S-")+uuid4().hex[:4])
        path.mkdir(parents=True)
        dump(path/"dataset.json",dataset)
        progress("Training Qwen3.5 2B · 3 epochs · held-out validation")
        launch(path,"train",14400)
        if path.name not in adapters():
            raise RuntimeError("Training did not save an adapter. See worker.log.")
        return path


def predict(p,run):
    name=status()["active"]
    if not name:
        raise ValueError("Select an adapter in Lab first.")
    run.report["models"]={"base":CHECKPOINT,"adapter":name}
    dump(run.path/"adapter-input.json",{"input":inputs(p,p.prompt),"adapter":str(ADAPTERS/name/"adapter")})
    launch(run.path,"predict",600)
    result=load(run.path/"adapter-result.json")
    entry={key:result[key] for key in ("input_tokens","output_tokens")}
    entry["phase"]="adapter"
    run.report["turns"].append(entry)
    try:
        mat=Surface.model_validate_json(result["response"])
    except ValueError as exc:
        entry["validation_error"]=str(exc)[:500]
        raise ValueError("The adapter returned invalid controls. The previous settings were kept. Try a different prompt or use Qwen single pass.") from exc
    entry["applied"]=mat.model_dump()
    return mat

"""Local Ollama lifecycle and input encoding."""
from __future__ import annotations

import base64
import io
import json
from pathlib import Path
import shutil
import subprocess
import time
from urllib import request, error

from PIL import Image


QWEN = "qwen3.5:4b"
EMBED = "nomic-embed-text:latest"
RULES = Path(__file__).with_name("rules.json")
API = "http://127.0.0.1:11434/api/"
OPENER = request.build_opener(request.ProxyHandler({}))


def api(endpoint, payload=None, timeout=420):
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    req = request.Request(API + endpoint, data=data, headers={"Content-Type": "application/json"})
    try:
        with OPENER.open(req, timeout=timeout) as response:
            return json.load(response)
    except error.HTTPError as exc:
        detail = exc.read(600).decode("utf-8", errors="replace")
        raise RuntimeError(f"Ollama {endpoint} returned {exc.code}: {detail}") from exc


def ensure_models(use_rag):
    try:
        tags = api("tags", timeout=3)
    except (error.URLError, TimeoutError):
        executable = shutil.which("ollama")
        if not executable:
            raise RuntimeError("Start Ollama on this computer first.")
        subprocess.Popen([executable, "serve"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                         creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        for _ in range(25):
            time.sleep(0.4)
            try:
                tags = api("tags", timeout=2)
                break
            except (error.URLError, TimeoutError):
                continue
        else:
            raise RuntimeError("Cannot reach Ollama at 127.0.0.1:11434.")
    wanted = [QWEN, EMBED] if use_rag else [QWEN]
    found = {m["name"]: m["digest"] for m in tags["models"] if m["name"] in wanted}
    for model in wanted:
        if model not in found:
            raise RuntimeError(f"Local model missing. Run ollama pull {model} first.")
    return found


def await_unload(model):
    # keep_alive=0 requests immediate unloading. Wait before starting Blender.
    until = time.monotonic() + 90
    while time.monotonic() < until:
        try:
            if all(m["name"] != model for m in api("ps", timeout=8)["models"]):
                return
        except (TimeoutError, error.URLError, ConnectionError):
            # Ollama can hold its process list while the GPU driver releases memory.
            pass
        time.sleep(0.4)
    raise RuntimeError(f"{model} is still loaded. Check other active Ollama sessions.")




def encode_image(path, limit):
    with Image.open(path) as image:
        rgb = image.convert("RGB")
        rgb.thumbnail(limit, Image.Resampling.LANCZOS)
        return encode_rgb(rgb)


def encode_rgb(rgb):
    tmp = io.BytesIO()
    rgb.save(tmp, format="JPEG", quality=93)
    return base64.b64encode(tmp.getvalue()).decode("ascii")


class FinishConflict(ValueError):
    """A valid tool call can still contradict the requested surface."""


SELECTION_PHASES = ("retrieve", "verify_surface", "select_notes")


def plan_seed(report):
    # Keep comparable planner seeds across modes regardless of retrieval calls.
    return report.get("seed", 42) + sum(t.get("phase") not in SELECTION_PHASES for t in report.get("turns", []))


def ask(report, messages, phase, schema, check, *, seed=None, context=6144):
    """One local structured call with a single repair attempt and full token accounting."""
    for attempt in (1, 2):
        call_seed = plan_seed(report) if seed is None else seed
        entry = {"phase":phase, "attempt":attempt, "images":len(messages[1].get("images", []))}
        report.setdefault("turns", []).append(entry)
        answer = api("chat", {"model":QWEN, "messages":messages, "stream":False,
            "think":False, "keep_alive":"15s" if phase in SELECTION_PHASES else 0,
            "format":schema.model_json_schema(),
            "options":{"num_ctx":context, "temperature":.12, "num_predict":380,
                       "seed":call_seed}})
        entry.update(input_tokens=answer.get("prompt_eval_count"), output_tokens=answer.get("eval_count"),
                     model_elapsed_s=round(answer.get("total_duration",0)/1e9,3))
        if phase not in SELECTION_PHASES:
            await_unload(QWEN)
        raw = answer["message"]["content"]
        try:
            reply = schema.model_validate_json(raw)
            check(reply)
        except FinishConflict as exc:
            entry.update(finish_conflict=str(exc), rejected=reply.model_dump())
            if attempt == 2:
                raise ValueError("Qwen could not resolve the metal finish. " + str(exc)) from exc
            messages += [{"role":"assistant","content":raw[:1000]},
                         {"role":"user","content":str(exc)}]
            continue
        except ValueError as exc:
            entry["validation_error"] = str(exc)[:500]
            if attempt == 2:
                raise ValueError(f"Qwen returned two invalid responses during {phase}.") from exc
            messages += [{"role":"assistant","content":raw[:1000]},
                         {"role":"user","content":"Correct the JSON arguments. "+str(exc)[:350]}]
            continue
        entry["decision"] = reply.model_dump()
        return reply

"""Hardware discovery, non-overlapping GPU stages and durable run logs."""
from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime
import json
import os
from pathlib import Path
import shutil
import subprocess
import threading
from time import perf_counter
from uuid import uuid4

import pynvml as nv

ROOT = Path(__file__).resolve().parent
RUNS = ROOT / "data" / "runs"


def chord_root():
    home = Path.home()
    if os.getenv("CHORD_REPO"):
        return Path(os.environ["CHORD_REPO"]).expanduser().resolve()
    folders = (ROOT / "ubisoft-laforge-chord", home / "OneDrive/Documents/ubisoft-laforge-chord",
               home / "Documents/ubisoft-laforge-chord")
    return next((p for p in folders if (p / "chord/__init__.py").is_file()), folders[0])


def blender_path():
    configured = os.getenv("BLENDER_EXE") or shutil.which("blender")
    if configured:
        return Path(configured).resolve()
    installs = Path(os.getenv("PROGRAMFILES", "C:/Program Files")) / "Blender Foundation"
    paths = sorted(installs.glob("Blender */blender.exe"), reverse=True)
    if paths:
        return paths[0]
    raise FileNotFoundError("Set BLENDER_EXE to the path of blender.exe.")
 

def dump(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")
    temp.replace(path)


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def chord_prompts(report):
    """Profile of a fresh extraction, also available as context on cache hits."""
    model = report.get("chord") or {}
    if "clip_prompts" in model:
        prompts = model["clip_prompts"]
        if isinstance(prompts, list) and prompts and all(
            isinstance(row, dict) and isinstance(row.get("label"), str)
            and type(row.get("tokens")) is int and type(row.get("slots")) is int
            and 0 < row["tokens"] <= row["slots"] for row in prompts
        ):
            return prompts, "measured"
    elif (model.get("model") == "Ubisoft/ubisoft-laforge-chord"
          and model.get("weights") == "chord_v1.safetensors"
          and model.get("checkpoint_revision") == "2b61fc12f316b4692c2a79651e03340427450735"
          and model.get("sd_config_revision") == "4e63672c03103b6c636b8fb4119ba982469b2955"):
        # Older workers only logged revisions. Re-tokenized the three stock v1
        # conditioning labels with the matching CLIP tokenizer, including BOS/EOS.
        return [{"label": label, "tokens": count, "slots": 77}
                for label, count in (("Basecolor",4), ("Normal",3), ("Roughness and Metallic",6))], "reconstructed"
    return [], "unavailable"


def chord_usage(report):
    # Cached chord.json belongs to the original extraction, never to this run.
    if report.get("cached") is True:
        return 0, "cached"
    if not any(s.get("name") == "chord" and s.get("status") == "ok"
               for s in report.get("stages", [])):
        return None, "unavailable"
    prompts, source = chord_prompts(report)
    return (sum(row["tokens"] for row in prompts) if prompts else None), source


def token_usage(report):
    """Sum all returned model turns, including repairs. Preserve missing telemetry."""
    turns = report.get("turns", [])

    def count(key):
        counts = [turn.get(key) for turn in turns]
        return sum(counts) if all(isinstance(n, int) for n in counts) else None

    incoming, outgoing = count("input_tokens"), count("output_tokens")
    total = incoming + outgoing if None not in (incoming, outgoing) else None
    embedded = report.get("embedding_input_tokens") if report.get("rag") else 0
    clip, source = chord_usage(report)
    return {"input_tokens": incoming, "output_tokens": outgoing, "total_tokens": total,
            "chord_input_tokens": clip, "chord_token_source": source,
            "qwen_calls": len(turns), "embedding_input_tokens": embedded}


def token_label(report):
    data = token_usage(report)
    def show(value):
        return f"{value:,}" if value is not None else "n/a"
    embedding = show(data["embedding_input_tokens"])
    return (f"Qwen   {show(data['input_tokens'])} in + {show(data['output_tokens'])} out"
            f" = {show(data['total_tokens'])} tokens     /     Nomic   {embedding}"
            f"     /     CHORD CLIP   {show(data['chord_input_tokens'])} ({data['chord_token_source']})")


def subprocess_log(cmd, path, timeout):
    with path.open("w", encoding="utf-8") as log:
        process = subprocess.run([str(x) for x in cmd], stdout=log, stderr=subprocess.STDOUT,
                                 timeout=timeout, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    if process.returncode:
        tail = path.read_text(encoding="utf-8", errors="replace")[-1300:]
        raise RuntimeError(f"{path.stem} failed with exit code {process.returncode}. See {path}.\n{tail}")


@contextmanager
def exclusive_gpu():
    """Prevent overlapping launches from the GUI, CLI or benchmark on Windows."""
    import msvcrt
    lock = ROOT / ".gpu.lock"
    with lock.open("a+b") as handle:
        handle.seek(0)
        try:
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError as exc:
            raise RuntimeError("Another material run is active. Wait for it to finish.") from exc
        try:
            yield
        finally:
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)


class Run:
    def __init__(self, root, stem, method, progress):
        self.start = perf_counter()
        self.path = root.resolve() / f"{datetime.now():%Y%m%d-%H%M%S}-{stem[:24]}-{method}-{uuid4().hex[:5]}"
        self.path.mkdir(parents=True)
        self.progress = progress
        self.report = {"method": method, "status": "running", "stages": [], "turns": [],
                       "revisions": 0, "valid_export": False, "api_fees_usd": 0.0}
        self.gpu = None
        try:
            nv.nvmlInit()
            self.gpu = nv.nvmlDeviceGetHandleByIndex(0)
            self.report["hardware"] = {"gpu": nv.nvmlDeviceGetName(self.gpu),
                     "driver": nv.nvmlSystemGetDriverVersion(),
                     "total_mib": round(nv.nvmlDeviceGetMemoryInfo(self.gpu).total / 2**20),
                     "method": "NVML device-wide memory used sampled every 100 ms"}
        except nv.NVMLError as exc:
            self.report["telemetry_error"] = str(exc)
            self.gpu = None

    def save(self):
        self.report["elapsed_s"] = round(perf_counter() - self.start, 3)
        self.report["token_usage"] = token_usage(self.report)
        self.report["schema_failures"] = sum("validation_error" in t for t in self.report["turns"])
        peaks = [t["peak_device_mib"] for t in self.report["stages"] if t.get("peak_device_mib") is not None]
        self.report["peak_device_mib"] = max(peaks, default=None)
        dump(self.path / "metrics.json", self.report)

    @contextmanager
    def stage(self, name, message):
        self.progress(message)
        entry = {"name": name, "status": "running"}
        self.report["stages"].append(entry)
        self.save()
        stop = threading.Event()

        def measure():
            while not stop.is_set() and self.gpu is not None:
                try:
                    used = round(nv.nvmlDeviceGetMemoryInfo(self.gpu).used / 2**20, 1)
                    entry["peak_device_mib"] = max(entry.get("peak_device_mib", 0), used)
                except nv.NVMLError as exc:
                    entry["telemetry_error"] = str(exc)
                    break
                stop.wait(0.1)

        sampler = threading.Thread(target=measure, daemon=True)
        start = perf_counter()
        sampler.start()
        try:
            yield
            entry["status"] = "ok"
        except BaseException:
            entry["status"] = "failed"
            raise
        finally:
            stop.set()
            sampler.join()
            entry["seconds"] = round(perf_counter() - start, 3)
            self.save()

    def finish(self):
        self.save()
        if self.gpu is not None:
            nv.nvmlShutdown()

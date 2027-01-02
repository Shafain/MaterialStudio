"""Shared editor choices, study groups and labels for historical runs."""
from typing import Literal

VERSION = 10
Mode = Literal["B0", "B1", "B2", "B3", "B4", "ALL"]
STUDY = ("B0", "B1", "B2", "B3", "B4")
SINGLE_RENDER = ("B0", "B1", "B2", "ALL")
CHOICES = {
    "B4": ("Best visual result", "Qwen compares up to three renders against your request. A roughness tie can trigger an intermediate preview."),
    "B3": ("Visual review", "Retrieve references and keep the last pass after up to two reviews."),
    "B2": ("RAG single pass", "Qwen selects references and proposes one edit. Cycles renders the approved result."),
    "B1": ("Qwen single pass", "One proposal from the texture and prompt. Cycles renders it without AI review."),
    "B0": ("CHORD only", "Render the original CHORD maps without a prompt, Qwen or retrieval. Your edit stays unchanged."),
    "ALL": ("All shader notes", "Qwen uses the full guide without retrieval. Cycles renders your approved edit once, with no AI review."),
}


def label(report):
    method = report.get("method", "?")
    if method == "B0" and (report.get("baseline")=="scripted" or (report.get("workflow_version") or 0) < 8):
        return "B0 · Scripted preset"
    if method == "B2" and "workflow_version" not in report:
        return "B2 · Earlier full review"
    if method in CHOICES:
        return method + " · " + CHOICES[method][0]
    return {"export": "Export", "extract": "CHORD"}.get(method, method)

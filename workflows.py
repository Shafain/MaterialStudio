"""Shared editor choices, study groups and labels for historical runs."""
from typing import Literal

VERSION = 7
Mode = Literal["B1", "B2", "B3", "B4", "ALL"]
STUDY = ("B0", "B1", "B2", "B3", "B4")
CHOICES = {
    "B4": ("Best visual result", "Review up to twice. Qwen checks your requested surface and scores the renders in two orders. The highest eligible average wins."),
    "B3": ("Visual review", "Retrieve references and keep the last pass after up to two reviews."),
    "B2": ("RAG single pass", "Qwen selects references for your request, then proposes one edit."),
    "B1": ("Qwen single pass", "Use the texture and your prompt without retrieval or rendering."),
    "ALL": ("All shader notes", "Qwen uses the full guide without retrieval. Cycles renders your approved edit once, with no AI review."),
}


def label(report):
    method = report.get("method", "?")
    if method == "B2" and "workflow_version" not in report:
        return "B2 · Earlier full review"
    if method in CHOICES:
        return method + " · " + CHOICES[method][0]
    return {"B0": "B0 · Scripted preset", "export": "Export", "extract": "CHORD"}.get(method, method)

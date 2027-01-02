"""Export project, run and Qwen call tables from local Studio logs, without inference."""
import csv
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from tempfile import NamedTemporaryFile

from runtime import RUNS, load, token_usage
from workflows import label


PROJECT = ("project_name", "input_file", "project_id")
COUNTS = ("qwen_calls", "qwen_input_tokens", "qwen_output_tokens", "qwen_total_tokens",
          "nomic_input_tokens", "chord_clip_input_tokens")
SUMMARY = PROJECT + ("runs",) + COUNTS + ("chord_token_source",)
RUN = PROJECT + ("run_id", "recorded_at", "status", "method", "workflow", "workflow_version") + COUNTS + ("chord_token_source",)
CALL = PROJECT + ("run_id", "call", "phase", "attempt", "qwen_input_tokens",
                  "qwen_output_tokens", "qwen_total_tokens")


def _cell(value):
    # Filenames and project names can look like spreadsheet formulas.
    if isinstance(value, str) and value.lstrip().startswith(("=", "+", "-", "@")):
        return "'" + value
    return value


def _write(path, fields, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    # An open spreadsheet can lock the existing file on Windows.
    stream = NamedTemporaryFile(mode="w", encoding="utf-8-sig", newline="", dir=path.parent,
                                suffix=".tmp", delete=False)
    temp = Path(stream.name)
    try:
        with stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            for row in rows:
                writer.writerow({k: _cell(v) for k, v in row.items()})
        temp.replace(path)
    except PermissionError as exc:
        raise PermissionError(f"Could not save {path.name}. Close it in your spreadsheet app or choose another folder.") from exc
    finally:
        temp.unlink(missing_ok=True)
    return path


def _run(folder, report):
    data = token_usage(report)
    name = str(report.get("input_file") or folder.name)
    key = str(report.get("project_id") or report.get("input_sha256") or folder.name)
    # Match the local timestamp shown in Lab, including for earlier runs.
    log = folder / "metrics.json"
    recorded = datetime.fromtimestamp(log.stat().st_mtime).isoformat(" ", timespec="seconds") if log.is_file() else None
    return dict(project_name=report.get("project") or name, input_file=name, project_id=key,
                run_id=folder.name, recorded_at=recorded, status=report["status"], method=report.get("method"),
                workflow=label(report), workflow_version=report.get("workflow_version"),
                qwen_calls=data["qwen_calls"], qwen_input_tokens=data["input_tokens"],
                qwen_output_tokens=data["output_tokens"], qwen_total_tokens=data["total_tokens"],
                nomic_input_tokens=data["embedding_input_tokens"],
                chord_clip_input_tokens=data["chord_input_tokens"],
                chord_token_source=data["chord_token_source"])


def _calls(row, turns):
    ids = {k: row[k] for k in (*PROJECT, "run_id")}
    for i, turn in enumerate(turns, start=1):
        incoming, outgoing = turn.get("input_tokens"), turn.get("output_tokens")
        total = incoming + outgoing if isinstance(incoming, int) and isinstance(outgoing, int) else None
        yield dict(ids, call=i, phase=turn.get("phase", "call"), attempt=turn.get("attempt", 1),
                   qwen_input_tokens=incoming, qwen_output_tokens=outgoing, qwen_total_tokens=total)


def _summary(rows):
    # If a count is unknown, leave that aggregate blank rather than undercount it.
    total = {k: rows[-1][k] for k in PROJECT}
    total["runs"] = len(rows)
    for key in COUNTS:
        values = [row[key] for row in rows]
        total[key] = sum(values) if None not in values else None
    sources = {r["chord_token_source"] for r in rows}
    total["chord_token_source"] = next(s for s in ("unavailable", "reconstructed", "measured", "cached")
                                       if s in sources)
    return total


def write_run_report(folder, report):
    return _write(folder / "tokens.csv", RUN, [_run(folder, report)])


def _logged_runs(root):
    """Read each saved editor run once. Never count the project summaries as runs."""
    for file in sorted(Path(root).glob("*/metrics.json")):
        try:
            report = load(file)
            if report["status"] == "running":
                continue
            row = _run(file.parent, report)
            details = list(_calls(row, report.get("turns", [])))
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            yield dict(run_id=file.parent.name, status="unreadable"), []
            continue
        yield row, details


def save_all_runs(destination, root=RUNS):
    """Save a fresh run table even if Excel has the automatic summary open."""
    rows = [row for row, _ in _logged_runs(root)]
    if not rows:
        raise ValueError("No saved runs yet. Run a workflow before saving the token report.")
    _write(Path(destination), RUN, rows)
    return len(rows)


def write_report(root=RUNS):
    root = Path(root)
    groups = defaultdict(list)
    runs, calls = [], []
    for row, details in _logged_runs(root):
        runs.append(row)
        calls.extend(details)
        if "project_id" in row:
            groups[row["input_file"], row["project_id"]].append(row)

    totals = [_summary(rows) for _, rows in sorted(groups.items())]
    target = _write(root.parent / "tokens.csv", SUMMARY, totals)
    _write(root.parent / "token_runs.csv", RUN, runs)
    _write(root.parent / "token_calls.csv", CALL, calls)
    return target


if __name__ == "__main__":
    print(write_report())

"""Build a plain text report from saved Studio jobs without calling any models."""
from collections import defaultdict
from pathlib import Path

from runtime import RUNS, load, token_usage

from workflows import label


def number(n):
    return f"{n:,}" if n is not None else "n/a"


def counts(data):
    return "".join(f"{number(data[key]):>11}" for key in
                   ("input_tokens", "output_tokens", "total_tokens", "embedding_input_tokens",
                    "chord_input_tokens"))


def write_report(root=RUNS):
    root = Path(root)
    groups = defaultdict(list)
    skipped = []
    files = sorted(root.glob("*/metrics.json"))
    for file in files:
        try:
            report = load(file)
            if report["status"] == "running":
                continue
            name = report.get("input_file") or file.parent.name
            key = (name, report.get("project_id") or report.get("input_sha256", file.parent.name))
            data = token_usage(report)
            groups[key].append((file.parent.name, report, data))
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            skipped.append(file.parent.name)

    lines = ["MATERIAL STUDIO    /    Local token usage", "",
             "Runs are grouped by source filename and project ID.",
             "Qwen totals include planning, visual reviews, comparisons and retries.",
             "Nomic input includes search queries and uncached notes or examples.",
             "CHORD CLIP counts map-label tokens including start and end markers, excluding padding.",
             "Cached maps use 0 new tokens. A ~ indicates a total containing reconstructed counts.",
             "Counts are separate by model. n/a means the model count is unavailable.",
             "Scope covers saved Studio runs. Rendering and source creation are excluded.",
             "", "PROJECT TOTALS", "",
             f"{'Project':<31}{'Runs':>5}{'Qwen in':>11}{'Qwen out':>11}{'Qwen sum':>11}{'Nomic in':>11}{'CHORD CLIP':>11}"]
    details = []
    for (filename, digest), entries in sorted(groups.items()):
        title = filename
        total = {}
        for key in ("input_tokens", "output_tokens", "total_tokens", "embedding_input_tokens", "chord_input_tokens"):
            values = [data[key] for _, _, data in entries]
            total[key] = sum(values) if None not in values else None
        estimated = any(d["chord_token_source"]=="reconstructed" for _,_,d in entries)
        mark = " ~" if estimated and total["chord_input_tokens"] is not None else ""
        lines.append(f"{title[:30]:<31}{len(entries):>5}{counts(total)}{mark}")
        details += ["", f"{title}   /   {filename}   /   {digest[:12]}",
                    f"{'Workflow':<31}{'Calls':>5}{'Qwen in':>11}{'Qwen out':>11}{'Qwen sum':>11}{'Nomic in':>11}{'CHORD CLIP':>11}"]
        for folder, report, data in entries:
            details += [f"{label(report):<31}{data['qwen_calls']:>5}{counts(data)}",
                        f"    {folder}   /   {report['status']}   /   CHORD {data['chord_token_source']}"]
            for i, turn in enumerate(report.get("turns", []), start=1):
                phase = turn.get("phase", "call")
                if turn.get("attempt", 1) > 1:
                    phase += " (retry)"
                details.append(f"    {i}. {phase:<19} {number(turn.get('input_tokens')):>7} in"
                               f"  +  {number(turn.get('output_tokens')):>5} out")
    lines += ["", "INDIVIDUAL RUNS"] + details
    if skipped:
        lines += ["", "Unreadable records excluded"] + skipped
    target = root.parent / "tokens.txt"
    target.parent.mkdir(parents=True,exist_ok=True)
    temp = target.with_suffix(".tmp")
    temp.write_text("\n".join(lines) + "\n", encoding="utf-8")
    temp.replace(target)
    return target


if __name__ == "__main__":
    print(write_report())

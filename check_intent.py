"""Reproduce the three local intent checks on text prompts and bundled samples."""
import argparse
from pathlib import Path
from types import SimpleNamespace

import advisor
import engine
import projects
import references
import workflows
from runtime import dump, exclusive_gpu, load, token_usage

CASES = Path(__file__).with_name("intent_cases.json")
FRESH = Path(__file__).with_name("fresh_cases.json")


def setup(case, models):
    report = dict(method="B2", models=models, seed=case["seed"], turns=[], rag=True, locked={})
    if "sample" not in case:
        # No image, category or example hints for the text-only challenge.
        return SimpleNamespace(prompt=case["prompt"], name="", lock=[False]*7,
                               surface=projects.Surface.values([.5,0,1,1,.12,0,.2])), report
    sample = case["sample"]
    title, index, _ = projects.SAMPLES[sample]
    label, values = projects.PRESETS[index]
    version = projects.Version(p=index, v=values, base=values, title=label)
    p = projects.Project(id=sample, name=title, file=sample+".png", prompt=case["prompt"],
                         mode="B2", metal="uniform", stack=[version],
                         lock=[k in case["locks"] for k in projects.Surface.model_fields])
    initial = p.surface.model_dump()
    rough, metal = projects.raw_means(p.raw)
    report.update(preset=label, initial=initial, locked={k:initial[k] for k in case["locks"]},
                  estimated=dict(roughness=rough, metalness=metal))
    return p, report


def misses(targets, actual):
    failed = []
    for key, target in targets.items():
        lo, hi = target if isinstance(target, list) else (target, target)
        if key not in actual or not lo-1e-6 <= actual[key] <= hi+1e-6:
            failed.append(key)
    return failed


def run_case(case, snapshot, models):
    p, report = setup(case, models)
    row = dict(id=case["id"], prompt=p.prompt, passed=False)
    try:
        references.retrieve(p, report, snapshot)
        ids = [r["id"] for r in report["retrieved"]]
        row.update(notes=ids, interpretation=report["guidance"])
        if "sample" in case:
            result, _, _ = engine.decision(SimpleNamespace(report=report), p, p.surface)
            row.update(initial=report["initial"], raw=report["turns"][-1]["decision"]["material"],
                       applied=result.model_dump())
        else:
            row.update(relevant=bool(set(ids).intersection(case["allowed"])),
                       first=bool(ids) and ids[0] in case["allowed"],
                       conflicts=sorted(set(ids).intersection(case["forbidden"])))
            row["passed"] = row["relevant"] and not row["conflicts"]
    except Exception as exc:
        # Count failed calls in the denominator. Continue to the next case.
        row["error"] = str(exc)[:300]
    if "targets" in case:
        row.update(raw_misses=misses(case["targets"], row.get("raw", {})),
                   misses=misses(case["targets"], row.get("applied", {})))
        row["passed"] = not row["misses"]
    elif case["categories"]:
        row["category_ok"] = report.get("guidance", {}).get("category") in case["categories"]
    row["tokens"] = token_usage(report)
    return row


def summarize(cases, rows):
    results = {}
    for group in ("I", "M", "C", "F"):
        items = [row for row in rows if row["id"].startswith(group)]
        if not items:
            continue
        totals = dict(requests=len(items), passed=sum(row["passed"] for row in items))
        if group == "I":
            totals.update(first=sum(bool(r.get("first")) for r in items),
                          relevant=sum(bool(r.get("relevant")) for r in items),
                          category_checks=sum("category_ok" in r for r in items),
                          category_matches=sum(bool(r.get("category_ok")) for r in items))
        else:
            checks = sum(len(c["targets"]) for c in cases if c["id"].startswith(group))
            totals.update(checks=checks, raw_passed=sum(not r["raw_misses"] for r in items),
                          raw_matches=checks-sum(len(r["raw_misses"]) for r in items),
                          matches=checks-sum(len(r["misses"]) for r in items))
        results[group] = totals
    return results


def evaluate(fresh=False):
    cases = load(FRESH if fresh else CASES)
    models = advisor.ensure_models(True)
    snapshot = dict(rules=load(advisor.RULES), examples=[])
    rows = []
    for case in cases:
        row = run_case(case, snapshot, models)
        rows.append(row)
        print(row["id"], "pass" if row["passed"] else "FAIL", row.get("notes", []),
              row.get("error", row.get("misses", "")), flush=True)
    return dict(workflow_version=workflows.VERSION, models=models, cases_hash=references.fingerprint(cases),
                rules_hash=references.fingerprint(snapshot["rules"]), notes=len(snapshot["rules"]),
                scope=("Fresh requests. B2 first proposals." if fresh else
                       "Development checks. Text retrieval and B2 first proposals.")+" No rendering or user ratings.",
                summary=summarize(cases, rows), cases=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Write per-case results to a new JSON file.")
    parser.add_argument("--fresh", action="store_true", help="Check eight additional requests on the same bundled samples.")
    args = parser.parse_args()
    with exclusive_gpu():
        result = evaluate(args.fresh)
    print(result["summary"])
    if args.output:
        dump(args.output, result)

"""Check the complete local Qwen selector on labeled prompts, without Blender."""
import argparse
from pathlib import Path
from types import SimpleNamespace

import advisor
import references
from projects import Surface
from runtime import dump, exclusive_gpu, load

# One expected note per prompt. Other retrieved notes can also be relevant.
CASES = [
    ("Make it look like a wall made from steel.", "unpainted-metal"),
    ("Keep the patches of chipped paint on this steel panel.", "metal-mask"),
    ("Make the brushed nickel more polished.", "polish"),
    ("Give this pavement a rain-soaked look.", "wet-film"),
    ("The leather is too shiny. Make it matte.", "matte"),
    ("I want the seams on this cushion to stand out.", "detail"),
    ("Brighten the base color a little.", "base-color"),
    ("What controls the strength of the clear coat?", "coat"),
    ("Turn this surface into a woven cotton fabric.", "woven-fabric"),
    ("Give the seat a natural leather finish.", "leather-grain"),
    ("I want the subtle grain of a walnut board.", "wood-grain"),
    ("Make it feel like rough granite.", "natural-stone"),
    ("Make a road out of dry asphalt.", "road-asphalt"),
    ("This is a plastic surface. Keep it nonmetallic.", "dielectric"),
]


def evaluate():
    notes = load(advisor.RULES)
    snapshot = {"rules": notes, "examples": []}
    known = {rule["id"] for rule in notes}
    versions = advisor.ensure_models(True)
    rows = []
    for prompt, expected in CASES:
        if expected not in known:
            raise ValueError(f"Unknown note {expected}")
        # No filename, preset, image or example can reveal the expected answer.
        project = SimpleNamespace(prompt=prompt, name="", lock=[False]*7,
                                  surface=Surface.values([.5,0,1,1,.12,0,.2]))
        report = {"models":versions, "turns":[], "seed":42}
        references.retrieve(project,report,snapshot)
        ids = [note["id"] for note in report["retrieved"]]
        rank = ids.index(expected)+1 if expected in ids else None
        rows.append(dict(prompt=prompt,expected=expected,returned=ids,rank=rank,
                         goal=report["guidance"]["goal"],category=report["guidance"]["category"],
                         intents=report["guidance"]["intents"],
                         candidates=report["selection"]["full_text_candidates"],
                         metal=report["guidance"].get("metal_request"),
                         qwen_calls=len(report["turns"])))
        print(f"{expected:<18} rank {rank or '-'}    {', '.join(ids)}", flush=True)
    return dict(scope="Labeled development prompts, notes only, one expected note per query",
                embedding_model=advisor.EMBED, digest=versions[advisor.EMBED],
                selector_model=advisor.QWEN,selector_digest=versions[advisor.QWEN],
                rules_hash=references.fingerprint(notes),note_count=len(notes),queries=len(rows),
                top1=sum(row["rank"]==1 for row in rows),
                top3=sum(row["rank"] in (1,2,3) for row in rows), cases=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Optional JSON file for these results")
    args = parser.parse_args()
    with exclusive_gpu():
        result = evaluate()
    print(f"Expected note first {result['top1']}/{result['queries']} · "
          f"within three {result['top3']}/{result['queries']}")
    if args.output:
        dump(args.output,result)

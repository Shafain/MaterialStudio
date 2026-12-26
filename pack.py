"""Build the course submission using a fixed set of source files and original samples."""
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ROOT=Path(__file__).resolve().parent
PUBLIC=[
    ".gitignore","README.md","requirements.txt","rules.json","tasks.json",
    "setup.cmd","setup-training.cmd","start.cmd","app.py","advisor.py","benchmark.py",
    "comparison.py","engine.py","extract.py","geometry.py","live.py","materials.py",
    "pack.py","pipeline.py","projects.py","render.py","runtime.py","test_studio.py",
    "training.py","train_worker.py","usage.py",
    ".vscode/tasks.json",".vscode/launch.json",".vscode/settings.json",
    "ui/index.html","ui/preview.js","ui/studio.css","ui/studio.js","ui/logo.svg",
    "demo/comparison.png","demo/material.blend","demo/settings.json",
]
PUBLIC += [f"assets/{name}.png" for name in
           ("marble","leather","nickel","walnut","canvas","steel","concrete","plastic")]
PUBLIC += [f"assets/{key}/{file}" for key in ("marble","leather","nickel") for file in
           ("basecolor.png","metalness.png","roughness.png","normal.png","chord.json")]


def package():
    output=ROOT.parent/"MaterialStudioDesktop.zip"
    temp=output.with_suffix(".partial")
    with ZipFile(temp,"w",compression=ZIP_DEFLATED,compresslevel=6) as z:
        for name in sorted(PUBLIC):
            source=ROOT/name
            if not source.resolve().is_relative_to(ROOT):
                raise ValueError("External file in package.")
            z.write(source,"MaterialStudioDesktop/"+name)
    with ZipFile(temp) as z:
        if len(z.namelist())!=len(PUBLIC) or z.testzip():
            raise IOError("The package did not pass verification.")
    temp.replace(output)
    return output


if __name__=="__main__":
    print(package())

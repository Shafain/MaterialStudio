"""One isolated study trial using the same controls, AI review and export as the editor."""
from pathlib import Path
import re

from pydantic import PrivateAttr

from engine import suggest, export
from materials import prepare_input, sha256
from projects import Project, Surface, Version, ensure_maps, raw_means
from runtime import Run, exclusive_gpu, dump
import workflows


class StudyProject(Project):
    """Keep all study inputs and fresh estimates out of the user's project list."""
    _directory: Path = PrivateAttr()
    study_method: str = ""

    @property
    def folder(self):
        return self._directory

    @property
    def raw(self):
        return self.folder / "estimates"

    def save(self):
        dump(self.folder / "project.json", self.model_dump())


def scripted(prompt, baseline):
    text=prompt.lower()
    matte=bool(re.search(r"\b(dry|matte|rough|less glossy|reduce harsh)\b",text))
    wet=bool(re.search(r"\b(wet|damp|satin|varnish)\b",text))
    glossy=bool(re.search(r"\b(polish\w*|glossy|sharpen)\b",text))
    r=.75 if matte else .28 if wet or glossy else baseline.roughness
    return Surface.values([r,baseline.metalness,1,.9 if wet else 1,.12,.35 if wet else 0,.18])


def remaster(texture,prompt,method,out,seed,progress=print,snapshot=None):
    if method != "B0" and method not in workflows.CHOICES:
        raise ValueError("Unknown study method.")
    with exclusive_gpu():
        run=Run(out,"trial",method,progress)
        report=run.report
        report.update(project="Study",workflow_version=workflows.VERSION,
                      input_file=texture.name,request=prompt,shape="sphere",angle=-31,
                      preset="CHORD estimate",locked={},seed=seed,roughness_mode="detail",metalness_mode="mask")
        try:
            prepare_input(texture,run.path/"source.png")
            report["input_sha256"]=sha256(run.path/"source.png")
            v=[.5,0,1,1,.12,0,.2]
            p=StudyProject(id="000000000000",name="Study",file=texture.name,prompt=prompt,study_method=method,
                           mode=method if method!="B0" else "B1",metal="mask",
                           stack=[Version(v=v,base=v,p=-1,title="CHORD estimates")])
            p._directory=run.path
            rough,metal=raw_means(ensure_maps(p,run))
            report["estimated"]={"roughness":rough,"metalness":metal}
            p.stack[0].v=[rough,metal,1,1,.12,0,.2]
            p.stack[0].base=p.stack[0].v.copy()
            report["initial"]=p.surface.model_dump()
            if method=="B0":
                p.stack[0].v=scripted(prompt,p.surface).array()
                p.save()
            else:
                suggest(run,p,snapshot=snapshot)
            export(run,p,{"size":1024,"include":[True,True,True]})
            report["status"]="complete"
        except Exception as exc:
            report.update(status="failed",error=str(exc)[:1400])
            raise
        finally:
            run.finish()
        return run.path

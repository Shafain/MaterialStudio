"""Desktop project store. Originals, estimates and job outputs are separate."""
from __future__ import annotations

import base64
import io
import re
import shutil
from pathlib import Path
from typing import Literal
from uuid import uuid4

import cv2
import numpy as np
from PIL import Image, ImageOps
from pydantic import BaseModel, ConfigDict, Field, field_validator

from materials import CHANNELS, MAPS, height_from_normal, prepare_input, sha256
from runtime import ROOT, chord_root, dump, load, subprocess_log
from workflows import Mode, VERSION

ASSETS = ROOT / "assets"
DATA = ROOT / "data"
PROJECTS, JOBS, CACHE = DATA / "projects", DATA / "runs", DATA / "cache"
SAMPLES = {"marble": ("Verde marble", 0, "Make it softer and more matte. Keep the fine veins visible."),
           "leather": ("Chestnut leather", 1, "Give it a wet, dark satin finish."),
           "nickel": ("Brushed alloy", 2, "Polish the metal. Keep the fine grain.")}
PRESETS = [
    ("Polished marble", [.18, 0, .41, 1.03, .06, .4, .18]),
    ("Leather", [.38, 0, 1.1, 1, .32, .22, .27]),
    ("Brushed nickel", [.36, .97, .69, 1.08, .07, .06, .21]),
    ("Worn walnut", [.66, 0, 1.03, .93, .26, .1, .31]),
    ("Fabric", [.84, 0, 1.25, .93, .17, 0, .25]),
    ("Steel", [.23, 1, .61, 1.02, .08, .05, .22]),
    ("Concrete", [.86, 0, 1.32, .94, .64, 0, .3]),
    ("Plastic", [.31, 0, .38, 1.06, .03, .18, .2]),
]
SHAPES = ("sphere", "plane", "cube")


class Surface(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, strict=True)
    roughness: float = Field(ge=0, le=1)
    metalness: float = Field(ge=0, le=1)
    normal_strength: float = Field(ge=0, le=1.5)
    color_gain: float = Field(ge=.55, le=1.35)
    height: float = Field(ge=0, le=1)
    coat_weight: float = Field(ge=0, le=1)
    coat_roughness: float = Field(ge=.05, le=.6)

    @classmethod
    def values(cls, array):
        return cls.model_validate(dict(zip(cls.model_fields, array, strict=True)))

    def array(self):
        return list(self.model_dump().values())


class Version(BaseModel):
    p: int = Field(ge=-1, lt=len(PRESETS))
    v: list[float]
    base: list[float]
    ai: bool = False
    title: str = Field(max_length=140)
    job: str = ""
    prompt: str = Field(default="", max_length=800)
    @field_validator("base", "v")
    @classmethod
    def validate_parameters(cls, v):
        return Surface.values(v).array()


class Project(BaseModel):
    id: str = Field(pattern=r"^(marble|nickel|leather|[a-f0-9]{12})$")
    name: str = Field(min_length=1, max_length=140)
    file: str = Field(max_length=280)
    prompt: str = Field(max_length=800, default="")
    stack: list[Version] = Field(min_length=1, max_length=60)
    at: int = Field(ge=0, lt=60, default=0)
    lock: list[bool] = Field(default_factory=lambda: [False]*7, min_length=7, max_length=7)
    shape: int = Field(ge=0, le=2, default=0)
    angle: int = Field(ge=-120, le=120, default=-31)
    workflow_version: int = VERSION
    mode: Mode = "B4"
    rough: Literal["detail", "uniform"] = "detail"
    metal: Literal["uniform", "mask", "custom"] = "uniform"
    view: Literal["original", "edited", "split"] = "edited"

    @property
    def folder(self):
        return PROJECTS / self.id

    @property
    def source(self):
        return (ASSETS / (self.id + ".png") if self.id in SAMPLES else self.folder / "source.png")

    @property
    def raw(self):
        # Key the cache by the normalized source, never by the filename.
        return ASSETS / self.id if self.id in SAMPLES else CACHE / sha256(self.source)

    @property
    def surface(self):
        return Surface.values(self.stack[self.at].v)

    def save(self):
        if not self.source.is_file() or self.at >= len(self.stack):
            raise ValueError("This project has no usable texture or history.")
        self.folder.mkdir(parents=True, exist_ok=True)
        dump(self.folder / "project.json", self.model_dump())
        dump(DATA / "last.json", {"id": self.id})

    def available(self):
        raw = self.raw
        return all((raw / (ch + ".png")).is_file() for ch in CHANNELS) and (raw / "chord.json").is_file()


def read_project(key):
    if not re.fullmatch(r"(marble|nickel|leather|[a-f0-9]{12})", key):
        raise ValueError("Invalid project ID.")
    saved = PROJECTS / key / "project.json"
    if saved.is_file():
        state = load(saved)
        # Previously B2 meant the complete visual workflow. Keep old histories intact.
        if "workflow_version" not in state:
            state["mode"] = "B1" if state.get("mode") == "B1" else "B4"
        project = Project.model_validate(state)
        if project.id != key or project.at >= len(project.stack):
            raise ValueError("Invalid project history.")
        return project
    name, i, prompt = SAMPLES[key]
    v = PRESETS[i][1]
    return Project(id=key, name=name, file=key+".png", prompt=prompt,
                   stack=[Version(p=i, v=v, base=v, title="Sample · "+PRESETS[i][0])])


def new_project(path):
    key = uuid4().hex[:12]
    folder = PROJECTS / key
    folder.mkdir(parents=True)
    prepare_input(path, folder / "source.png")
    # Retain the original input unmodified. No external paths are needed to reopen a project.
    shutil.copyfile(path, folder / ("original"+path.suffix.lower()))
    v = chord_surface(.52, 0).array()
    p = Project(id=key, file=path.name, name=path.stem[:140], metal="mask",
                stack=[Version(p=-1, v=v, base=v, title="Imported texture")])
    p.save()
    return p


def set_mask(p, path):
    with Image.open(path) as im, Image.open(p.source) as src:
        if im.width*im.height > 36_000_000:
            raise ValueError("Choose a mask smaller than 36 megapixels.")
        ImageOps.exif_transpose(im).convert("L").resize(src.size, Image.Resampling.BILINEAR).save(p.folder/"mask.png")
    p.metal = "custom"
    p.save()


def encoded(path, size=384):
    with Image.open(path) as im:
        im.thumbnail((size, size), Image.Resampling.LANCZOS)
        im = im.convert("RGB")
        buf = io.BytesIO()
        im.save(buf, format="PNG")
        return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def shelf():
    items = []
    for key in list(SAMPLES) + sorted(x.name for x in PROJECTS.glob("*/") if x.name not in SAMPLES):
        try:
            p = read_project(key)
            # Show the same source as Presets for built-in materials, and bound custom previews.
            thumbnail = p.source.as_uri() if key in SAMPLES else encoded(p.source, 448)
            items.append(dict(id=key, name=p.name, file=p.file, image=thumbnail,
                              sample=key in SAMPLES, method=p.stack[p.at].title))
        except (OSError, ValueError, IndexError, KeyError):
            continue
    return items


def payload(p):
    entry = {"project": p.model_dump(), "source": encoded(p.source, 512), "maps": {}}
    if (p.folder/"mask.png").is_file():
        entry["mask"] = encoded(p.folder/"mask.png")
    if p.available():
        raw = p.raw
        entry["maps"] = {key: encoded(raw / (key+".png")) for key in CHANNELS}
        with Image.open(raw / "normal.png") as image:
            nrm = np.asarray(image.convert("RGB").resize((384,384)),np.float32)/255
        buf = io.BytesIO()
        Image.fromarray((height_from_normal(nrm)*255).astype("uint8")).save(buf,format="PNG")
        entry["maps"]["height"] = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
        entry["means"] = raw_means(raw)
    return entry


def raw_means(raw):
    return [float(cv2.imread(str(raw/(ch+".png")), cv2.IMREAD_GRAYSCALE).mean()/255)
            for ch in ("roughness", "metalness")]


def metal_evidence(p):
    """Summarize actual maps so one source mean cannot stand in for a finish."""
    raw = p.raw
    def samples(path):
        with Image.open(path) as image:
            return np.asarray(image.convert("L").resize((128,128), Image.Resampling.BOX), np.float32)/255

    def spread(values):
        return [round(float(v), 3) for v in np.percentile(values, [10,50,90])]

    metal = samples(raw/"metalness.png")
    stats = {"base_color_luma": spread(samples(raw/"basecolor.png")),
             "roughness": spread(samples(raw/"roughness.png")),
             "metalness": spread(metal),
             "flat_metal_map": bool(metal.max() == metal.min())}
    if p.metal == "custom":
        stats["editable_fraction"] = round(float(samples(p.folder/"mask.png").mean()), 3)
    return stats


def ensure_maps(p, run):
    raw = p.raw
    if p.available():
        run.report["cached"] = True
        run.report["chord"] = load(raw / "chord.json")
        return raw
    if p.id in SAMPLES:
        raise ValueError("Missing bundled maps. Restore the assets directory.")
    run.report["cached"] = False
    with run.stage("chord", "CHORD · estimating color, normals, roughness and metalness"):
        repo = chord_root()
        python = repo / ".venv/Scripts/python.exe"
        if not python.is_file():
            raise FileNotFoundError("Set CHORD_REPO to the local CHORD repository. See README.md.")
        subprocess_log([python, "-B", ROOT/"extract.py", "--repo", repo, "--input", p.source, "--out", raw],
                       run.path/"chord.log", 480)
        run.report["chord"] = load(raw / "chord.json")
    return raw


def scaled_size(src, side):
    factor = side/max(src)
    return tuple(max(1, int(round(dim*factor))) for dim in src)


def chord_surface(rough, metal):
    """Display raw map means, keep unit gains and disable extra relief and coating."""
    return Surface.values([rough,metal,1,1,0,0,.2])


def bake(p, mat, folder, side):
    """Non-destructive editing. Always start from the same maps, including on review passes."""
    raw = p.raw
    folder.mkdir(parents=True, exist_ok=True)
    with Image.open(p.source) as im:
        size = scaled_size(im.size, side)
    def read(path, mode):
        with Image.open(path) as im:
            return np.asarray(im.convert(mode).resize(size, Image.Resampling.LANCZOS), np.float32)/255.0
    def save(ch, values, bits=8):
        if not np.isfinite(values).all():
            raise ValueError("Map contains invalid data: " + ch)
        maximum = 65535 if bits==16 else 255
        Image.fromarray(np.rint(np.clip(values,0,1)*maximum).astype("uint16" if bits==16 else "uint8")).save(folder/(ch+".png"))
    # Preserve the four CHORD channels exactly at the requested resolution. This
    # also applies when an unmodified baseline is restored and exported later.
    if (mat.height == 0 and p.rough == "detail" and p.metal == "mask"
            and mat == chord_surface(*raw_means(raw))):
        means = {}
        for key in CHANNELS:
            mode = "L" if key in ("roughness","metalness") else "RGB"
            values = read(raw/(key+".png"),mode)
            save(key,values)
            if mode == "L":
                means[key+"_mean"] = float(values.mean())
        # Keep the five-map export format. CHORD supplies no separate height.
        save("height",np.zeros(size[::-1],np.float32),16)
        return {"pixels":list(size), "chord_only":True, **means}
    color = read(raw/"basecolor.png", "RGB")
    linear = np.where(color<=.04045, color/12.92, ((color+.055)/1.055)**2.4)
    linear = np.clip(linear*mat.color_gain, 0, 1)
    save("basecolor", np.where(linear<=.0031308, linear*12.92, 1.055*linear**(1/2.4)-.055))
    del color, linear
    rough = read(raw/"roughness.png", "L")
    if p.rough=="detail":
        rough = np.clip(mat.roughness+(rough-rough.mean()), 0, 1)
    else:
        rough.fill(mat.roughness)
    save("roughness", rough)
    metal = read(raw/"metalness.png", "L")
    if p.metal=="mask":
        metal = np.clip(mat.metalness+(metal-metal.mean()), 0, 1)
    elif p.metal=="custom":
        mask = read(p.folder/"mask.png","L")
        metal = (1-mask)*metal+mask*mat.metalness
    else:
        metal.fill(mat.metalness)
    save("metalness", metal)
    # Bump strength is independent of the tangent normal slider in the editor.
    original_normal = read(raw/"normal.png", "RGB")
    save("height", height_from_normal(original_normal), 16)
    n = original_normal*2-1
    n[:, :, :2] *= mat.normal_strength
    n[:, :, 2] = np.maximum(n[:, :, 2], .0001)
    n /= np.maximum(np.linalg.norm(n,axis=2,keepdims=True), .00001)
    normal = n*.5+.5
    save("normal", normal)
    for name in MAPS:
        with Image.open(folder/(name+".png")) as im:
            if im.size != size:
                raise ValueError("Incorrect map resolution.")
            im.verify()
    return {"pixels": list(size), "roughness_mean": float(rough.mean()), "metalness_mean": float(metal.mean())}

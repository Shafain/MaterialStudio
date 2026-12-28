"""Local approved materials and hybrid retrieval over two independent collections."""
from __future__ import annotations

import hashlib
import json
import re
import shutil
from typing import Literal

import numpy as np
from PIL import Image
from pydantic import BaseModel, Field

import advisor
import guidance
from materials import sha256
from projects import CACHE, DATA, SHAPES, Surface, raw_means
from runtime import dump, load

EXAMPLES = DATA / "examples"
MIN_RATING = 4


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def texture_key(source):
    """Pixel identity survives metadata and filename changes."""
    with Image.open(source) as im:
        return hashlib.sha256(str(im.size).encode() + im.convert("RGB").tobytes()).hexdigest()


def source_sample(path):
    """Small RGB sample for detecting likely JPEG and resize derivatives in a study."""
    with Image.open(path) as im:
        return im.width/im.height, np.asarray(
            im.convert("RGB").resize((32,32), Image.Resampling.BOX), dtype=np.float32)


def resembles(sample, other):
    """Conservatively exclude a near copy with matching aspect and average colors."""
    ratio, pixels=sample
    other_ratio, other_pixels=other
    if abs(ratio/other_ratio-1)>.02:
        return False
    return float(np.mean((pixels-other_pixels)**2)) <= 16


def mask_key(p):
    return sha256(p.folder/"mask.png") if p.metal == "custom" else None


class Example(BaseModel):
    id: str = Field(pattern=r"^[a-f0-9]{32}$")
    approved: Literal[True]
    enabled: bool = True
    texture: str = Field(pattern=r"^[a-f0-9]{64}$")
    input_sha256: str
    caption: str = Field(min_length=1, max_length=800)
    category: str = Field(min_length=1, max_length=40)
    rating: int = Field(ge=1, le=5, strict=True)
    estimated: dict[str, float]
    initial: Surface
    material: Surface
    roughness_mode: str
    metalness_mode: str
    mask_sha256: str | None
    shape: str
    angle: int
    preview: str = Field(pattern=r"^render-[a-f0-9]{16}\.png$")


def describe(p, caption, category, rating):
    caption = caption.strip()
    if not caption or len(caption) > 800:
        raise ValueError("Describe the result in 1 to 800 characters.")
    if category not in guidance.CATEGORIES or type(rating) is not int or rating not in range(1, 6):
        raise ValueError("Choose a material and a rating from 1 to 5.")
    if not p.available():
        raise ValueError("Generate CHORD maps before saving a reference.")
    texture = texture_key(p.source)
    mask = mask_key(p)
    key = fingerprint([texture, " ".join(caption.casefold().split()), category, p.rough, p.metal, mask])[:32]
    rough, metal = raw_means(p.raw)
    render_id = fingerprint([p.surface.model_dump(), p.shape, p.angle, mask])[:16]
    return Example(id=key, approved=True, caption=caption, texture=texture, input_sha256=sha256(p.source),
                   category=category, rating=rating, estimated={"roughness":rough, "metalness":metal},
                   initial=Surface.values(p.stack[p.at].base), material=p.surface, roughness_mode=p.rough,
                   metalness_mode=p.metal, mask_sha256=mask, shape=SHAPES[p.shape], angle=p.angle,
                   preview=f"render-{render_id}.png")


def save(example, source, preview):
    """Publish the metadata only after its source and approved Cycles render are on disk."""
    folder = EXAMPLES / example.id
    folder.mkdir(parents=True, exist_ok=True)
    for src, name in [(source, "source.png"), (preview, example.preview)]:
        target = folder/name
        if src.resolve() == target.resolve():
            continue
        temp = target.with_suffix(".tmp")
        shutil.copyfile(src, temp)
        with Image.open(temp) as image:
            image.verify()
        temp.replace(target)
    dump(folder/"example.json", example.model_dump())


def records():
    rows = []
    for path in sorted(EXAMPLES.glob("*/example.json")):
        try:
            row = Example.model_validate(load(path))
            if (row.id != path.parent.name or row.category not in guidance.CATEGORIES or
                    set(row.estimated) != {"roughness", "metalness"} or
                    not (path.parent/"source.png").is_file() or not (path.parent/row.preview).is_file()):
                continue
            rows.append(row.model_dump())
        except (OSError, ValueError):
            continue
    return rows


def set_enabled(key, enabled):
    if type(enabled) is not bool:
        raise ValueError("Choose whether to include this reference.")
    row = next((x for x in records() if x["id"] == key), None)
    if not row:
        raise ValueError("This example is unavailable.")
    row["enabled"] = enabled
    dump(EXAMPLES/key/"example.json", row)


def eligible(row):
    return row["approved"] and row["enabled"] and row["rating"] >= MIN_RATING


def library():
    rows = records()
    rows.sort(key=lambda row: (EXAMPLES/row["id"]/"example.json").stat().st_mtime, reverse=True)
    return {"count": len(rows), "active": sum(map(eligible, rows)), "min_rating": MIN_RATING,
            "categories": list(guidance.CATEGORIES),
            "items": [dict(id=r["id"], category=r["category"], caption=r["caption"],
                           enabled=r["enabled"], rating=r["rating"], material=r["material"],
                           source=(EXAMPLES/r["id"]/"source.png").as_uri(),
                           render=(EXAMPLES/r["id"]/r["preview"]).as_uri()) for r in rows]}


def corpus(excluded=()):
    """A study supplies a frozen snapshot, excluding every held-out input at once."""
    notes = load(advisor.RULES)
    rows = [r for r in records() if eligible(r) and r["texture"] not in excluded]
    return {"rules": notes, "examples": rows}


def vector_scores(query, documents, report):
    """Cache document embeddings per text and model. Never persist the search query."""
    import faiss
    folder = CACHE/"vectors"/report["models"][advisor.EMBED][:16]
    folder.mkdir(parents=True, exist_ok=True)
    vectors, pending = {}, {}
    for doc in documents:
        if doc in vectors or doc in pending:
            continue
        path = folder/(fingerprint(doc) + ".npy")
        if path.is_file():
            try:
                vector = np.load(path, allow_pickle=False)
                if vector.ndim == 1 and np.isfinite(vector).all():
                    vectors[doc] = vector
                    continue
            except (OSError, ValueError, EOFError):
                pass
        pending[doc] = path
    report.update(uncached_documents=len(pending), cached_documents=len(vectors), embedding_input_tokens=0)
    incoming = ["search_query: " + query] + ["search_document: " + doc for doc in pending]
    embedded = []
    for start in range(0, len(incoming), 24):
        batch = incoming[start:start+24]
        previous = report["embedding_input_tokens"]
        report["embedding_input_tokens"] = None
        result = advisor.api("embed", {"model": advisor.EMBED, "input": batch, "keep_alive": 0})
        tokens = result.get("prompt_eval_count")
        report["embedding_input_tokens"] = previous + tokens if None not in (previous,tokens) else None
        advisor.await_unload(advisor.EMBED)
        if len(result["embeddings"]) != len(batch):
            raise ValueError("Nomic returned an incomplete embedding batch.")
        embedded.extend(result["embeddings"])
    query_vector = np.array(embedded[:1], dtype=np.float32)
    for (doc, path), values in zip(pending.items(), embedded[1:], strict=True):
        vectors[doc] = np.asarray(values, dtype=np.float32)
        temp = path.with_suffix(".tmp")
        with temp.open("wb") as f:
            np.save(f, vectors[doc])
        temp.replace(path)
    matrix = np.ascontiguousarray([vectors[doc] for doc in documents], dtype=np.float32)
    faiss.normalize_L2(matrix)
    faiss.normalize_L2(query_vector)
    index = faiss.IndexFlatIP(matrix.shape[1])
    index.add(matrix)
    scores, ids = index.search(query_vector, len(documents))
    result = np.zeros(len(documents))
    result[ids[0]] = scores[0]
    return result.tolist()


def incompatible(wanted, candidate):
    # A rule covering both directions of a control can be useful for either one.
    for a, b in [("dry","wet"), ("matte","wet"), ("matte","polish"), ("darken","brighten"),
                 ("less-detail","detail"), ("less-detail","more-detail")]:
        if {a,b} <= candidate or {a,b} <= wanted:
            continue
        if (a in wanted and b in candidate) or (b in wanted and a in candidate):
            return True
    return False


def keywords(prompt):
    return set(re.findall(r"[a-z]{4,}", prompt.casefold())) - {
        "this", "that", "with", "have", "make", "like", "give", "keep", "more", "look",
        "texture", "material", "finish", "surface", "please", "from", "should", "want"}


def retrieve(p, report, snapshot=None):
    data = snapshot if snapshot is not None else corpus()
    notes, examples = data["rules"], data["examples"]
    intent = report["guidance"]
    material, tags = intent["category"], set(intent["intents"])
    query = p.prompt + " Material: " + material
    metal = intent.get("metal_request")
    if metal:
        query += f". Requested finish: {metal['name']}, {metal['finish']}."
    report.update(rule_hash=fingerprint(notes), library_hash=fingerprint(examples),
                  eligible_examples=len(examples))
    candidates = []
    for row in examples:
        if not eligible(row) or (material != "Other" and row["category"] != material):
            continue
        if metal:
            prior_metal = guidance.metal_request(row["caption"])
            if prior_metal:
                wanted, previous = metal["finish"], prior_metal["finish"]
                if (wanted == "metal surface" and previous == "covered metal" or
                        "metal surface" not in (wanted,previous) and previous != wanted):
                    continue
        prior = set(guidance.intents(row["caption"]))
        if incompatible(tags, prior):
            continue
        candidates.append(row)
    docs = [item["text"] for item in notes] + [r["category"] + ". " + r["caption"] for r in candidates]
    if not docs:
        report.update(embedding_input_tokens=0, retrieved=[], examples=[])
        return
    scores = vector_scores(query, docs, report)
    ranked = []
    for rule, semantic in zip(notes, scores[:len(notes)], strict=True):
        groups = rule.get("categories", [])
        cues = set(rule.get("intents", []))
        if material != "Other" and groups and material not in groups:
            continue
        if incompatible(tags, cues) or set(rule.get("avoid", [])) & tags:
            continue
        hits = sorted(tags & cues)
        same = material != "Other" and material in groups
        # Avoid filling unused slots with weak, unrelated finish suggestions.
        if not hits and (metal or (not same and semantic < .75)):
            continue
        score = .6*semantic + .25*bool(hits) + .15*same
        ranked.append(dict(rule, semantic=round(semantic,4), matched=hits, category_match=same,
                           score=round(score,4)))
    report["retrieved"] = sorted(ranked, key=lambda r: -r["score"])[:3]
    matches = []
    for row, semantic in zip(candidates, scores[len(notes):], strict=True):
        shared = tags & set(guidance.intents(row["caption"]))
        overlap = keywords(guidance.positive(p.prompt)) & keywords(row["caption"])
        same = material != "Other" and material == row["category"]
        if semantic < .5 or not (shared or overlap or (same and semantic >= .75)):
            continue
        delta = sum(abs(report["estimated"][k]-row["estimated"][k]) for k in ("roughness","metalness")) / 2
        score = .5*semantic + .15*same + .15*bool(shared or overlap) + .1*(1-delta) + .1*row["rating"]/5
        if score >= .6:
            fields = ("id", "category", "caption", "estimated", "material", "rating", "roughness_mode", "metalness_mode")
            matches.append(dict({k:row[k] for k in fields}, score=round(score,4), semantic=round(semantic,4),
                                matched=sorted(shared), category_match=same, map_distance=round(delta,4)))
    report["examples"] = sorted(matches, key=lambda r: -r["score"])[:2]

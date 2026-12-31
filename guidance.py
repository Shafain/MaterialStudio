"""Conservative prompt checks. Every comparison uses the original slider values."""
import re

from projects import Surface

CATEGORIES = {
    "Metal": r"metal(?:lic)?|steel|alloy|alumin(?:ium|um)|nickel|copper|brass|iron|titanium|chrome",
    "Leather": r"leather|suede",
    "Fabric": r"fabric|textile|weave|cloth|canvas|cape|cloak|cotton|wool|denim",
    "Wood": r"wood(?:en)?|walnut|oak|timber|plank[s]?",
    "Asphalt": r"asphalt|tarmac|blacktop",
    "Stone": r"stone|rock[s]?|marble|granite|slate|concrete|brick[s]?|ceramic|clay",
    "Plastic": r"plastic|polymer|vinyl|rubber",
    "Other": r"(?!)",
}
LABELS = {
    "roughness": r"(?<!coat )roughness",
    "metalness": r"metalness|metallic",
    "normal_strength": r"normal strength|normals?",
    "color_gain": r"color gain|brightness",
    "height": r"height|bump strength",
    "coat_weight": r"coat weight|clear ?coat(?: weight)?",
    "coat_roughness": r"coat roughness",
}
LIMITS = {name: (spec["minimum"], spec["maximum"]) for name, spec in
          Surface.model_json_schema()["properties"].items()}


def clauses(prompt):
    text = re.sub(r"\s+", " ", prompt.lower().replace("’", "'").replace("_", " "))
    return re.split(r"[,;!?]|\.(?!\d)|\b(?:but|instead|and then|and|while|yet)\b", text)


def positive(prompt):
    return ", ".join(re.split(r"\b(?:avoid|without|don't|do not|not|no|never)\b", s)[0].strip()
                     for s in clauses(prompt))


def category(request, fallback=""):
    for source in (positive(request), fallback):
        text = re.sub(r"[_-]+", " ", source.lower())
        text = re.sub(r"\b(?:non |not |less )?metallic\s*(?:=|:|to)?\s*\d+\.?\d*%?|\bnon ?metallic\b", "", text)
        for name, pattern in CATEGORIES.items():
            if re.search(rf"\b(?:{pattern})\b", text):
                return name
    return "Other"


def intents(prompt):
    """Match common positive descriptions. Leave ambiguous instructions to vision."""
    text = positive(prompt)
    # A complaint describes the input, not the requested highlight.
    text = re.sub(r"\btoo (?:shiny|glossy|reflective)\b", "less glossy", text)
    text = re.sub(r"\btoo (?:matte|dull)\b", "shinier", text)
    tags = set()
    if re.search(r"\b(?:coat|topcoat|clearcoat|clear coat)\b", text):
        tags.add("coat")
    if re.search(r"\b(less glossy|less shiny|less reflective|matte|matt|rougher|reduce harsh reflections)\b", text):
        tags.add("matte")
    if re.search(r"\b(wet|damp|rain[- ]soaked|soaked|lacquered|varnish\w*)\b", text):
        tags.add("wet")
    if re.search(r"\b(dry|dusty)\b", text):
        tags.add("dry")
    if re.search(r"\b(polish\w*|(?<!less )glossy|(?<!less )shiny|shinier|mirror|sharpen the highlights)\b", text):
        tags.add("polish")
    if re.search(r"\b(detail\w*|veins?|weave|texture detail|grain|grooves?|cracks?|relief|pattern|seams?)\b", text):
        direction = re.search(r"\b(reduce|decrease|soften|flatten|remove|less|increase|enhance|emphasize|sharpen|more)"
                              r"\b[^,]{0,32}\b(grain|detail\w*|relief|weave|grooves?|cracks?|seams?)\b", text)
        if direction:
            tags.add("less-detail" if direction[1] in ("reduce","decrease","soften","flatten","remove","less")
                     else "more-detail")
        else:
            tags.add("detail")
    if re.search(r"\b(darken\w*|darker|dark (?:(?:wet|satin|matte|glossy|polished) )*finish)\b", text):
        tags.add("darken")
    if re.search(r"\b(brighten\w*|brighter|lighten\w*|lighter)\b", text):
        tags.add("brighten")
    for pair in ({"darken","brighten"}, {"dry","wet"}, {"matte","polish"}):
        if pair <= tags:
            tags -= pair
    return sorted(tags)


def relative_change(text, pattern, start):
    """A percentage after 'to' is absolute. 'By' and 'higher/lower' are relative."""
    direction = r"(increase|raise|boost|decrease|reduce|lower|cut)"
    amount = r"(\d*\.?\d+)\s*%"
    match = re.search(direction + r" (?:the )?" + pattern + r"\s+(?:by\s+)?" + amount, text)
    if match:
        delta = float(match[2]) * (1 if match[1] in ("increase","raise","boost") else -1)
    else:
        match = re.search(pattern + r"\s+(?:by\s+)?" + amount + r"\s*(higher|more|lower|less)\b", text)
        if not match:
            return None
        delta = float(match[1]) * (1 if match[2] in ("higher","more") else -1)
    return round(start * (1 + delta / 100), 6)


def metal_request(request):
    """Describe the requested finish for retrieval and vision, never a slider value."""
    text = positive(request).replace("-", " ").strip(" ,")
    # Only the destination in "turn a steel wall into wood" is a material request.
    target = re.split(r"\b(?:into|look like|resemble|made (?:out )?(?:of|from))\b", text)[-1].strip()
    if re.search(r"\b(?:steel (?:blue|grey|gray)|colou?red|colou?r only|less metal(?:lic|ness)|"
                 r"(?:decrease|reduce|lower) (?:the )?metalness|"
                 r"(?:to|like) (?:a |an |the )?(?:wood\w*|stone|leather|fabric|plastic|concrete))\b", target):
        return None
    name = re.search(rf"\b({CATEGORIES['Metal']})\b", target)
    if not name:
        return None
    metal = "metal" if name[0] == "metallic" else name[0]
    # Chipped paint can reveal metal. A continuous opaque layer hides it.
    if re.search(r"\b(?:chip\w*|patch\w*|flake\w*|flaking|peel\w*|partial\w*|mixed|"
                 r"spots?|flecks?|areas?|islands?|showing through|wear through|mask\w*|trim|accents?)\b", text):
        finish = "mixed metal"
    elif re.search(r"\b(?:paint\w*|enamel\w*|opaque|fully rusted|completely rusted|covered in rust)\b", text):
        finish = "covered metal"
    elif re.search(r"\b(?:rust\w*|oxid\w*|patina\w*|dirty|dirt|grime|grimy|tarnish\w*)\b", text):
        finish = "mixed metal"
    elif re.search(r"\b(?:bare|exposed|unpainted|pure|clean|solid|fully metallic)\b", text):
        finish = "exposed metal"
    else:
        finish = "metal surface"
    return {"name": metal, "finish": finish}


def requirements(p, preset, *, category_override=None, reading=None):
    """Use Qwen's interpretation in RAG modes. Keep explicit controls and locks authoritative."""
    initial = p.surface.model_dump()
    text = p.prompt.lower().replace("_", " ").replace("’", "'")
    tags = list(reading["intents"]) if reading is not None else intents(text)
    active = positive(text)
    kind = category_override or (reading["category"] if reading is not None else category(p.prompt, preset + " " + p.name))
    metal = None
    if kind == "Metal":
        if reading is None:
            metal = metal_request(text)
        elif reading["metal_finish"] != "none":
            metal = {"name": reading["metal_name"].strip() or "metal", "finish": reading["metal_finish"]}
    requested = {}
    warnings = []

    def set_range(key, low, high, reason):
        requested[key] = {"min": low, "max": high, "reason": reason}

    normal = initial["normal_strength"]
    # A model's description alone must never change a slider in RAG modes.
    if reading is None:
        gain = initial["color_gain"]
        if "darken" in tags:
            set_range("color_gain", .55, max(.55, round(gain-.05,6)), "Darker than the starting material")
        elif "brighten" in tags:
            set_range("color_gain", min(1.35, round(gain+.05,6)), 1.35, "Brighter than the starting material")
        if "less-detail" in tags:
            set_range("normal_strength", 0, max(0, round(normal-.05,6)), "Reduce surface detail")
        elif "more-detail" in tags:
            set_range("normal_strength", min(1.5,round(normal+.05,6)), 1.5, "Increase surface detail")
    if re.search(r"\b(non[- ]?metallic|dielectric)\b", active) or re.search(
            r"\b(no metalness|without (?:a )?metal(?:ness|lic)|not (?:a )?metal(?:lic)?|"
            r"avoid (?:a )?metallic|(?:don't|do not) make it metallic)\b", text):
        set_range("metalness", 0, 0, "Nonmetallic surface")
    if re.search(r"\b(?:no|without) (?:a |the )?(?:clear ?)?coat\b", text) or re.search(
            r"\bremove (?:the )?(?:clear ?)?coat\b", active):
        set_range("coat_weight", 0, 0, "No clear coat")

    for locked, (name, alias) in zip(p.lock, LABELS.items(), strict=True):
        pattern = rf"\b(?:{alias})\b"
        relative = relative_change(active, pattern, initial[name])
        match = re.search(pattern + r"\s*(?:(?:to|of|at|is|=|:)\s*)?([+-]?(?:\d*\.)?\d+)\s*(%)?", active)
        keep = re.search(r"\b(?:keep|retain|preserve|lock|(?:don't|do not|never) (?:change|remove|reduce|strip)|without removing) "
                         r"(?:(?:its|the|same|current|original|base) )*" + pattern, text)
        if name == "color_gain" and not ({"darken","brighten"} & set(tags)):
            keep = keep or re.search(r"\b(?:keep|preserve|preserving|retain|don't change|do not change)\b"
                                     r"[^.;]{0,55}\b(?:colors?|colours?|albedo|brightness)\b", text)
        if keep:
            set_range(name, initial[name], initial[name], "Keep the starting value")
        if relative is not None or match:
            value = relative if relative is not None else float(match[1]) / (100 if match[2] else 1)
            low, high = LIMITS[name]
            if not low <= value <= high:
                raise ValueError(f"Use a {name.replace('_',' ')} target between {low} and {high}.")
            set_range(name, value, value, "Relative change" if relative is not None else "Explicit target")
        if locked:
            rule = requested.pop(name, None)
            if rule and not rule["min"] <= initial[name] <= rule["max"]:
                warnings.append(f"Locked {name.replace('_',' ')} overrides the request.")
    result = {"category": kind, "intents": tags, "bounds": requested,
              "warnings": warnings, "initial_normal": normal}
    if reading is not None:
        result["goal"] = reading["goal"]
    if metal and "metalness" not in requested:
        if p.lock[1]:
            if not any("Locked metalness" in w for w in warnings):
                warnings.append("Metalness is locked. Only the other settings can change the finish.")
        else:
            result["metal_request"] = metal
            tags.append(metal["finish"])
    return result


def enforce(surface, guidance):
    values = surface.model_dump()
    fixes = []
    for name, rule in guidance["bounds"].items():
        value = max(rule["min"], min(values[name], rule["max"]))
        if value != values[name]:
            fixes.append({"property": name, "from": values[name], "to": value, "reason": rule["reason"]})
            values[name] = value
    return Surface.model_validate(values), fixes


def finish_checks(surface, guidance):
    """Soft indicators are tie-breakers, never grounds to overwrite a user control."""
    tags = guidance["intents"]
    outcomes = {}
    if "wet" in tags:
        outcomes["wet highlights"] = surface.coat_weight >= .25 or surface.roughness <= .35
    if "matte" in tags:
        outcomes["broad highlights"] = surface.roughness >= .55 and surface.coat_weight <= .2
    if "polish" in tags:
        outcomes["sharp highlights"] = surface.roughness <= .35 or (surface.coat_weight >= .3 and surface.coat_roughness <= .25)
    if "dry" in tags:
        outcomes["dry surface"] = surface.coat_weight <= .2
    if "detail" in tags:
        outcomes["surface detail"] = surface.normal_strength >= .7
    if "less-detail" in tags:
        outcomes["reduced detail"] = surface.normal_strength < guidance.get("initial_normal", 1)
    if "more-detail" in tags:
        outcomes["enhanced detail"] = surface.normal_strength > guidance.get("initial_normal", 1)
    return outcomes

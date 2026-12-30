"""Matched Cycles previews and measurements for close material comparisons."""

import re
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def _detail_windows(path):
    """Compare aligned texture structure without rewarding a brightness increase."""
    with Image.open(path) as image:
        gray = np.asarray(image.convert("L"), dtype=np.float32)
    h, w = gray.shape
    windows = []
    # The central region stays inside the subject on all three studio shapes.
    for radius in (.20, .28):
        t = int(min(w, h) * radius)
        if t < 8:
            return []
        crop = gray[h//2-t:h//2+t, w//2-t:w//2+t]
        band = cv2.GaussianBlur(crop, (0, 0), .9) - cv2.GaussianBlur(crop, (0, 0), 3)
        deviation = float(band.std())
        if deviation < 1:  # less than one gray level of texture
            return []
        windows.append((band - band.mean()) / deviation)
    return windows


def roughness_evidence(folder, leaders, tags, request):
    """Resolve only a controlled roughness comparison with a matching request."""
    varied = {k for k in leaders[0]["material"] if len({x["material"][k] for x in leaders}) > 1}
    if varied != {"roughness"} or not set(tags).intersection({"polish", "matte", "detail"}):
        return None
    reference = _detail_windows(folder / "pass-0" / "before.png") if "detail" in tags else []
    records = []
    for item in leaders:
        path = folder / item["render"]
        with Image.open(path.parent / "maps" / "roughness.png") as im:
            mean = float(np.mean(np.asarray(im.convert("L"))) / 255)
        areas = _detail_windows(path) if reference else []
        detail = [float(np.mean(a * b)) for a, b in zip(reference, areas) if a.shape == b.shape]
        records.append({"pass": item["pass"], "roughness": mean, "detail": detail})

    # Require a consistent advantage in both crops. Near-equal correlations
    # should not override the requested highlight direction.
    if "detail" in tags:
        if any(len(r["detail"]) != 2 for r in records):
            return None
        for candidate in records:
            if all(min(a - b for a, b in zip(candidate["detail"], other["detail"])) >= .01
                   for other in records if other is not candidate):
                return dict(result="detail", winner=candidate["pass"], measurements=records)
        if any(max(r["detail"][i] for r in records) - min(r["detail"][i] for r in records) >= .01
               for i in range(2)):
            return None  # Conflicting or ambiguous detail evidence.

    # Do not turn a subtle finish request into an extreme. Cap the benefit at
    # the endpoints suggested in the studio's polish and matte shader notes.
    if re.search(r"\b(satin|slight\w*|subtle\w*|lightly|gentle\w*|moderate\w*)\b", request, re.I):
        return None
    if ("polish" in tags) == ("matte" in tags):
        return None
    polish = "polish" in tags
    def merit(row):
        return -max(.12, row["roughness"]) if polish else min(.90, row["roughness"])
    ranked = sorted(records, key=merit, reverse=True)
    if merit(ranked[0]) - merit(ranked[1]) < .01:
        return None
    return dict(result="polish" if polish else "matte", winner=ranked[0]["pass"], measurements=records)


def contact_sheet(before, after, target):
    with Image.open(before) as a, Image.open(after) as b:
        if a.size != b.size:
            raise ValueError("Both views must have the same dimensions.")
        w, h = a.size
        footer = round(w * 0.09375)
        result = Image.new("RGB", (2*w, h+footer), "#121920")
        result.paste(a, (0, 0))
        result.paste(b, (w, 0))
    pen = ImageDraw.Draw(result)
    size = max(14, round(w*0.029))
    try:
        font = ImageFont.truetype("seguisb.ttf", size)
    except OSError:
        font = ImageFont.load_default(size=size)
    for i, caption in enumerate(("01    ORIGINAL", "02    REMASTERED")):
        pen.text((w*(i+0.5),h+footer/2),caption,fill=("#E3E8ED","#A5E4D6")[i],
                 font=font,anchor="mm")
    result.save(target)

"""Matched Cycles previews and anonymous comparisons for the visual judge."""

from PIL import Image, ImageDraw, ImageFont


def tie_sheet(paths):
    """Put each candidate and its letter together, with no original or pass numbers."""
    tiles = []
    for path in paths:
        with Image.open(path) as image:
            image.thumbnail((512, 576), Image.Resampling.LANCZOS)
            tiles.append(image.convert("RGB"))
    w, h = tiles[0].size
    if any(tile.size != (w, h) for tile in tiles):
        raise ValueError("Tied previews must use the same framing.")
    if all(tile == tiles[0] for tile in tiles[1:]):
        return None
    header = 48
    result = Image.new("RGB", (len(tiles)*w, h+header), "#121920")
    pen = ImageDraw.Draw(result)
    font = ImageFont.load_default(size=30)
    for i, tile in enumerate(tiles):
        result.paste(tile, (i*w, header))
        pen.text(((i+.5)*w, header/2), "ABC"[i], fill="white", font=font, anchor="mm")
    return result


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

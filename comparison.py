"""Place two unaltered color-managed renders on the same labeled comparison sheet."""

from PIL import Image, ImageDraw, ImageFont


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

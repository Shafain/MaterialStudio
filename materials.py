"""Texture input and relative height reconstruction shared by all workflows."""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

CHANNELS = ("basecolor", "normal", "roughness", "metalness")
MAPS = (*CHANNELS, "height")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare_input(source: Path, target: Path):
    with Image.open(source) as im:
        if im.format not in {"JPEG", "PNG", "WEBP", "BMP", "TIFF"}:
            raise ValueError("Choose a PNG, JPEG, BMP, WebP or TIFF texture.")
        if min(im.size) < 64 or im.width * im.height > 36_000_000:
            raise ValueError("Use an image at least 64 px per side and at most 36 megapixels.")
        rgb = ImageOps.exif_transpose(im).convert("RGB")
        rgb.thumbnail((2048, 2048), Image.Resampling.LANCZOS)
        rgb.save(target)
        return rgb.size


def height_from_normal(normal):
    """Periodic least-squares integration. Y goes down in an image and up in UV space."""
    nx, ny, nz = np.moveaxis(normal * 2 - 1, -1, 0)
    p = np.clip(-nx / np.maximum(nz, 0.1), -4, 4)
    q = np.clip(ny / np.maximum(nz, 0.1), -4, 4)
    h, w = p.shape
    fx = (2 * np.pi * np.fft.rfftfreq(w))[None, :]
    fy = (2 * np.pi * np.fft.fftfreq(h))[:, None]
    denom = fx**2 + fy**2
    denom[0, 0] = 1
    z = -1j * (fx * np.fft.rfft2(p) + fy * np.fft.rfft2(q)) / denom
    field = np.fft.irfft2(z, s=(h, w))
    low, high = np.percentile(field, [1, 99])
    if high - low < 1e-5:
        return np.full((h, w), 0.5)
    return np.clip((field - low) / (high - low), 0, 1)

"""Compare matched sRGB images. Optionally score edges from a control image or an alpha mask."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage


def pixels(path):
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"), dtype=np.float64) / 255


def luma(x):
    return x @ [0.2126, 0.7152, 0.0722]


def ssim(x, y):
    """Mean local luminance SSIM with an 11x11 Gaussian window."""

    def blur(v):
        return ndimage.gaussian_filter(v, 1.5, radius=5)

    a, b = blur(x), blur(y)
    contrast = 2 * (blur(x * y) - a * b) + 0.03**2
    variance = blur(x * x) - a * a + blur(y * y) - b * b + 0.03**2
    light = (2 * a * b + 0.01**2) / (a * a + b * b + 0.01**2)
    return float((light * contrast / variance)[5:-5, 5:-5].mean())


def edges(image):
    y = ndimage.gaussian_filter(luma(image), 1)
    strength = np.hypot(ndimage.sobel(y, axis=0), ndimage.sobel(y, axis=1))
    return strength > np.percentile(strength, 95)


def compare(reference, sample, control=None, mask=None):
    a, b = pixels(reference), pixels(sample)
    if a.shape != b.shape:
        raise ValueError(f"Image sizes differ: {a.shape}, {b.shape}")
    mse = float(np.mean((a - b) ** 2))
    result = {
        "mse": mse,
        "identical": mse == 0,
        "psnr_db": -10 * math.log10(mse) if mse else None,
        "ssim_y": ssim(luma(a), luma(b)),
    }
    if control:
        target = edges(pixels(control))
        if target.shape != a.shape[:2] or not target.any():
            raise ValueError("Use a nonuniform control at the same size")

        def coverage(image):
            return float((ndimage.distance_transform_edt(~edges(image))[target] <= 3).mean())

        result.update(edge_coverage_reference=coverage(a), edge_coverage_sample=coverage(b))
    if mask:
        with Image.open(mask) as image:
            region = np.asarray(image.getchannel("A")) < 128
        if region.shape != a.shape[:2] or region.all() or not region.any():
            raise ValueError("Expected an alpha mask with both transparent and opaque regions")
        delta = np.abs(a - b)
        result.update(mae_inside=float(delta[region].mean()), mae_outside=float(delta[~region].mean()))
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reference", type=Path)
    p.add_argument("sample", type=Path)
    p.add_argument("--control", type=Path)
    p.add_argument("--mask", type=Path, help="RGBA source with transparent area to edit")
    args = p.parse_args()
    print(json.dumps(compare(**vars(args)), indent=2))

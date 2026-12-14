"""Create offline pose, strength and outpainting cases from the supplied Qwen 2.1 and FLUX.1 API graphs."""

import argparse
import colorsys
import json
from pathlib import Path

from PIL import Image, ImageDraw

WORKFLOWS = Path(__file__).resolve().parents[1] / "workflows"


def skeleton():
    # OpenPose COCO body order. The arm at image left is lifted above the head.
    points = [
        (500, 180),
        (504, 270),
        (404, 270),
        (298, 205),
        (285, 65),
        (604, 270),
        (710, 347),
        (800, 430),
        (439, 548),
        (371, 735),
        (323, 955),
        (570, 548),
        (632, 712),
        (708, 925),
        (478, 153),
        (523, 153),
        (447, 172),
        (556, 172),
    ]
    limbs = [
        (1, 2),
        (1, 5),
        (2, 3),
        (3, 4),
        (5, 6),
        (6, 7),
        (1, 8),
        (8, 9),
        (9, 10),
        (1, 11),
        (11, 12),
        (12, 13),
        (1, 0),
        (0, 14),
        (14, 16),
        (0, 15),
        (15, 17),
    ]
    canvas = Image.new("RGB", (1024, 1024))
    draw = ImageDraw.Draw(canvas)

    def color(index, value=1.0):
        return tuple(round(255 * c) for c in colorsys.hsv_to_rgb(index / 18, 1, value))

    for i, (a, b) in enumerate(limbs):
        draw.line([points[a], points[b]], fill=color(i, 0.6), width=14)
    for i, (x, y) in enumerate(points):
        draw.ellipse((x - 8, y - 8, x + 8, y + 8), fill=color(i))
    return canvas


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--reference", type=Path, help="Optional source image for the outpainting case")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)

    def write(name, graph):
        (args.out / (name + ".json")).write_text(json.dumps(graph, indent=2) + "\n", encoding="utf8")

    skeleton().save(args.out / "pose.png")
    graph = json.loads((WORKFLOWS / "qwen-21-turbo-canny.json").read_text(encoding="utf8"))
    graph["3"]["inputs"]["prompt"] = (
        "Full length sports photograph of an adult runner in a yellow jacket, black trousers and white sneakers "
        "on a coastal path, blue sky, sunny day"
    )
    del graph["15"]  # Feed the pose directly, without a Canny pass.
    graph["14"]["inputs"]["image"] = "pose.png"
    graph["17"]["inputs"]["image"] = ["14", 0]
    for name, strength in [("zero", 0.0), ("half", 0.5), ("full", 1.0)]:
        graph["17"]["inputs"]["strength"] = strength
        write("pose-" + name, graph)
    graph["10"]["inputs"]["model"] = ["1", 0]
    for node in ("14", "16", "17"):
        del graph[node]
    write("pose-base", graph)

    if args.reference:
        with Image.open(args.reference) as source:
            if source.width % 16 or source.height % 16:
                p.error("Choose a source with both dimensions divisible by 16")
            canvas = Image.new("RGBA", (source.width + 256, source.height))
            canvas.paste(source.convert("RGB"), (128, 0))
            canvas.save(args.out / "expanded.png")
        graph = json.loads((WORKFLOWS / "flux.1-fill.json").read_text(encoding="utf8"))
        graph["10"]["inputs"]["image"] = "expanded.png"
        graph["3"]["inputs"]["text"] = "A cat holding a sign in a sunlit room, plants and windows, photograph"
        write("outpaint", graph)


if __name__ == "__main__":
    main()

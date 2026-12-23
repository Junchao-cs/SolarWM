"""Write a local, standalone MP4 comparison page. No serving or inference port."""

import argparse
from html import escape
from pathlib import Path
from urllib.parse import quote


def review(paths, output):
    cards = []
    for path in paths:
        path = path.resolve(strict=True)
        if path.parent != output.parent.resolve() or path.suffix != ".mp4":
            raise ValueError("Choose MP4 files next to the output HTML")
        cards.append(
            f'<figure><video controls playsinline preload="metadata" '
            f'src="{quote(path.name)}"></video><figcaption>{escape(path.stem)}</figcaption></figure>'
        )
    template = Path(__file__).with_name("static") / "index.html"
    with output.open("x", encoding="utf-8") as file:
        file.write(template.read_text().replace("<!--videos-->", "".join(cards)))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("videos", type=Path, nargs="+")
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    review(args.videos, args.out)

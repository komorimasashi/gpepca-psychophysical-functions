"""Independent comparison of generated figures to the supplied TeX assets.
Optional dependencies: pdfplumber and Pillow. Coordinates in PDF points
relative to the top left. No write access to the paper figures is required.
"""

import csv, json, hashlib
from pathlib import Path
import pdfplumber
from PIL import Image, ImageChops

ROOT = Path(__file__).resolve().parents[1]
COUNTS = {1: 40, 2: 40, 3: 18, 4: 18, 5: 18, 9: 27, 10: 27, 11: 24}


def paths(filename, number):
    with pdfplumber.open(filename) as doc:
        curves = doc.pages[0].curves
        if number == 2:
            return [
                [((c["x0"] + c["x1"]) / 2, (c["top"] + c["bottom"]) / 2)]
                for c in curves
                if len(c["pts"]) == 10
            ]
        # Ignore outlined text, axes and legend. Remove duplicate vertices
        # where the PDF exporter closes a shaded confidence band.
        selected = []
        for curve in curves:
            points = curve["pts"]
            if number == 11:
                if len(points) <= 3 or (
                    len(points) < 100 and curve["linewidth"] != 1.4
                ):
                    continue
            elif len(points) < 70:
                continue
            selected.append(
                [p for i, p in enumerate(points) if i == 0 or points[i - 1] != p]
            )
        return selected


def compare(a, b, n):
    if not b.is_file():
        return "missing", None, "MISSING"
    if a.suffix == ".png":
        x, y = [Image.open(p).convert("RGB") for p in (a, b)]
        if x.size != y.size:
            return "dimensions", None, "REVIEW"
        diff = ImageChops.difference(x, y)
        r, g, blue = diff.split()
        maximum = ImageChops.lighter(ImageChops.lighter(r, g), blue)
        pixels = sum(maximum.histogram()[1:])
        peak = maximum.getextrema()[1]
        return (
            f"different RGB pixels (peak delta {peak}/255)",
            pixels,
            "MATCH" if pixels == 0 else "REVIEW",
        )
    left, right = paths(a, n), paths(b, n)
    if (
        len(left) != COUNTS[n]
        or len(right) != COUNTS[n]
        or list(map(len, left)) != list(map(len, right))
    ):
        return "path structure", None, "REVIEW"
    error = max(
        abs(x - y)
        for u, v in zip(left, right)
        for p, q in zip(u, v)
        for x, y in zip(p, q)
    )
    return "max coordinate error (pt)", error, "MATCH" if error < 0.001 else "REVIEW"


mapping = json.loads((ROOT / "docs/reproduction_map.json").read_text(encoding="utf-8"))
rows = []
for f in mapping["figures"]:
    a, b = ROOT / f["published_asset"], ROOT / f["generated"]
    if hashlib.sha256(a.read_bytes()).hexdigest() != f["published_sha256"]:
        raise ValueError(f"Reference asset changed: {a}")
    row = [f["number"], f["title"], *compare(a, b, f["number"])]
    rows.append(row)
    print(*row)
with (ROOT / "results/figure_comparison.csv").open(
    "w", newline="", encoding="utf-8-sig"
) as out:
    writer = csv.writer(out)
    writer.writerow(["Figure", "Title", "Metric", "Difference", "Result"])
    writer.writerows(rows)
if any(r[-1] != "MATCH" for r in rows):
    raise SystemExit(
        "Check results/figure_comparison.csv. Rendering can depend on fonts and library versions."
    )

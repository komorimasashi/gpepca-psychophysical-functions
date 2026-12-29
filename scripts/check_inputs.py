"""Check input files and participant alignment without loading pickle files."""

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
IDS = [f"S{i:02d}" for i in range(1, 13)]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def main():
    rectangle = ROOT / "data/rectangle"
    points = set()
    for i in range(1, 21):
        data = rows(rectangle / f"data{i}.csv")
        require(
            len(data) == 50 and all(1 <= float(r["beauty"]) <= 7 for r in data),
            f"Rectangle participant {i}",
        )
        points.update(float(r["random_value"]) for r in data)
    require(len(points) == 997, "Unexpected rectangle input count")

    raw = ROOT / "data/shampoo"
    results = ROOT / "results/shampoo"
    payload = json.loads(next((results / "tool_payload").glob("*.json")).read_text())
    expected = {
        f"{c}{s}_{kind}.txt"
        for c in "ABCDE"
        for s in IDS
        for kind in ("response", "result")
    }
    require(
        {p.name for p in raw.glob("*.txt")} == expected, "Unexpected input filenames"
    )
    for c in "ABCDE":
        saved = payload["concepts"][c]
        require(
            saved["subject_names"] == IDS
            and saved["subject_ids"] == list(range(1, 13)),
            f"Visualization IDs for {c}",
        )
        folder = results / "shampoo_constrained_gpepca_2400" / f"concept_{c}"
        blocks = rows(folder / "subject_task_blocks.csv")
        require([r["subject_name"] for r in blocks] == IDS, f"Model IDs for {c}")
        basis = []
        for s in IDS:
            prefix = c + s
            coords = [
                list(map(float, line.split()))
                for line in (raw / f"{prefix}_result.txt").read_text().splitlines()
            ]
            pairs = [
                list(map(float, line.split()))
                for line in (raw / f"{prefix}_response.txt").read_text().splitlines()
            ]
            require(len(coords) == 202 and all(len(x) == 3 for x in coords), prefix)
            require(len(pairs) == 100 and all(len(pair) == 2 for pair in pairs), prefix)
            indices = {i for pair in pairs for i in pair}
            require(
                len(indices) == 200
                and all(i.is_integer() and 0 <= i < 202 for i in indices),
                prefix,
            )
            basis.extend(coords[int(i)] for i in sorted(indices))
        require(basis == saved["basis"], f"Stimulus order for {c}")
    print(
        "PASS: 20 rectangle participants, 12 shampoo IDs across 5 concepts, 6000 pairs."
    )


if __name__ == "__main__":
    main()

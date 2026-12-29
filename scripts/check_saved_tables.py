"""Check the 60 manuscript table cells against saved results (no model fitting)."""

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    mapping = json.loads((ROOT / "docs/reproduction_map.json").read_text())
    cells = []
    for row in mapping["table_cell_checks"]:
        path = ROOT / row["source"]
        table = row["table"]
        if table == 3:
            with path.open(newline="") as f:
                data = {r["parameter"]: r["value"] for r in csv.DictReader(f)}
            values = [float(data[f"length_feature_{i}"]) for i in (1, 2, 3)]
            values.append(float(data["kernel_variance"]))
            digits = 2
        else:
            data = json.loads(path.read_text())
            if table in (1, 4):
                ratios = data["variants"]["unregularized"]["ratio"][:3]
                values = [100 * x for x in ratios] + [100 * sum(ratios)]
                digits = 2
            elif table == 2:
                if row["field"].startswith("diagonal"):
                    values = [data["score_correlations_5x5"][i][i] for i in range(3)]
                else:
                    values = data["same_rank_component_function_L2_cosines"][:3]
                digits = 4
            elif table == 5:
                _, metric, fields = row["field"].split(".")
                values = [data["metrics"][metric][field] for field in fields.split("/")]
                digits = 4 if "cosine" in metric else 2
            else:
                raise ValueError(f"Unsupported table: {table}")
        actual = [f"{x:.{digits}f}" for x in values]
        for i, (value, shown, expected) in enumerate(
            zip(values, actual, row["published"], strict=True), 1
        ):
            cells.append(
                [table, row["row"], i, value, shown, expected, shown == expected]
            )
    with (ROOT / "results/table_comparison.csv").open(
        "w", newline="", encoding="utf-8-sig"
    ) as out:
        writer = csv.writer(out)
        writer.writerow(
            ["Table", "Row", "Column", "Unrounded", "Displayed", "Manuscript", "Match"]
        )
        writer.writerows(cells)
    if len(cells) != 60 or not all(r[-1] for r in cells):
        raise SystemExit(
            f"See results/table_comparison.csv for differences: {[r for r in cells if not r[-1]]}"
        )
    print("PASS: 60 displayed cells in 5 tables match the reanalysis manuscript.")


if __name__ == "__main__":
    main()

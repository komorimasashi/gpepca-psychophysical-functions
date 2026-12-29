"""Run the whole paper from observed data. Do not read a precomputed model."""

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser()
parser.add_argument(
    "--no-browser",
    action="store_true",
    help="Only omit the PNG export for Figures 6 and 7.",
)
args = parser.parse_args()
for key in [
    "VECLIB_MAXIMUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OMP_NUM_THREADS",
]:
    os.environ[key] = "1"


def run(path):
    print(">>>", path, flush=True)
    env = os.environ.copy()
    if path.endswith("plot_leave_one_out.py") and env.get("FIG8_MPL_DIR"):
        env["PYTHONPATH"] = str(Path(env["FIG8_MPL_DIR"]).resolve())
    subprocess.run(
        [sys.executable, "-B", str(ROOT / path)], check=True, cwd=ROOT, env=env
    )


for path in [
    "analysis/rectangle/run_04_within_participant_full_marginal_likelihood.py",
    "analysis/gpepca/compute.py",
    "analysis/gpepca/check_closed_form.py",
    "analysis/fpca/compare.py",
    "analysis/leave_one_out/analyze.py",
    "analysis/figures/plot_leave_one_out.py",
    "analysis/shampoo/refit.py",
    "analysis/figures/plot_shapes.py",
    "analysis/figures/plot_posteriors.py",
    "scripts/check_inputs.py",
    "scripts/check_saved_tables.py",
    "scripts/check_visualization.py",
]:
    run(path)
if not args.no_browser:
    run("scripts/render_tool.py")
print("Done. See results/figures and results/table_comparison.csv")

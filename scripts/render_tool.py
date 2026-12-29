"""Render Figures 6 and 7 locally with headless Chrome or Chromium."""

import json
import os
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/figures"
OUT.mkdir(parents=True, exist_ok=True)
chrome = next(
    (
        p
        for p in [
            os.environ.get("CHROME"),
            shutil.which("google-chrome"),
            shutil.which("chromium"),
            shutil.which("chromium-browser"),
            "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
            r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        ]
        if p and Path(p).is_file()
    ),
    None,
)
if not chrome:
    raise SystemExit("Set CHROME to the Chrome/Chromium executable.")
template = (
    ROOT / "analysis/shampoo/tools/shampoo_interactive/index_direct_gradient_paper.html"
).read_text(encoding="utf-8")
data = json.loads(
    (
        ROOT
        / "results/shampoo/tool_payload/shampoo_gppca_interactive_payload_direct_gradient.json"
    ).read_text(encoding="utf-8")
)
data["concept_order"] = ["C", "D"]
data["concepts"] = {c: data["concepts"][c] for c in "CD"}
key = 'await fetch("/api/payload")'
if template.count(key) != 1:
    raise ValueError("Check the interactive HTML template")
html = template.replace(
    key,
    "new Response(JSON.stringify("
    + json.dumps(data, ensure_ascii=False).replace("</", r"<\/")
    + "))",
)
with TemporaryDirectory() as tmp:
    source = Path(tmp) / "tool.html"
    source.write_text(html, encoding="utf-8")
    for i, c in enumerate("CD", 1):
        target = Path(tmp) / f"shampoo_tool_{c}.png"
        cmd = [
            chrome,
            "--headless",
            "--disable-background-networking",
            "--disable-sync",
            "--no-first-run",
            "--disable-extensions",
            "--disable-gpu",
            "--host-resolver-rules=MAP * ~NOTFOUND",
            f"--user-data-dir={tmp}/profile{c}",
            "--window-size=1280,720",
            "--force-device-scale-factor=1",
            "--virtual-time-budget=2000",
            f"--screenshot={target}",
            source.as_uri() + f"?concept={c}&x{i}=1&trailAxis={i}",
        ]
        subprocess.run(cmd, check=True, timeout=90)
        if target.stat().st_size < 20000:
            raise RuntimeError("Check rendering")
        shutil.copyfile(target, OUT / target.name)

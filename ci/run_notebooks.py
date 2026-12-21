"""Executes the Kalman filter notebooks headless and saves every figure.

The notebooks were written for older library versions, so a short setup cell
is run first in the same kernel: it restores matplotlib.mlab.normpdf (removed
in matplotlib 3.1) with scipy's equivalent. The notebook files themselves are
not changed. Figures go to results/<notebook>/ and a table of cells, errors
and figures goes to results/summary.md.

The IMU plus GPS notebook must run cleanly. The two Kalman_Filter notebooks
have a few exploratory cells near the end that fail on a fresh kernel; those
are listed in the summary rather than failing the run.
"""
import base64
import os
import sys
import time

import nbformat
from nbclient import NotebookClient

NOTEBOOKS = [
    ("Kalman_Filter.ipynb", False),
    ("Kalman_Filter_input.ipynb", False),
    ("Multisensor+Data+Fusion+with+acceleration+and+position.ipynb", True),
]
SETUP = """
import matplotlib
matplotlib.use("Agg")
import matplotlib.mlab as _mlab
from scipy.stats import norm as _norm
if not hasattr(_mlab, "normpdf"):
    _mlab.normpdf = lambda x, mu, sigma: _norm.pdf(x, mu, sigma)
"""

os.makedirs("results", exist_ok=True)
rows, failed = [], False
for path, must_pass in NOTEBOOKS:
    nb = nbformat.read(path, as_version=4)
    nb.cells.insert(0, nbformat.v4.new_code_cell(SETUP))
    short = os.path.splitext(path)[0].split("+")[0]
    out_dir = os.path.join("results", short)
    os.makedirs(out_dir, exist_ok=True)
    start = time.time()
    try:
        NotebookClient(nb, timeout=300, kernel_name="python3", allow_errors=True).execute()
    except Exception:  # noqa: BLE001  (timeout or dead kernel)
        failed = True
    bad = []
    for i, cell in enumerate(nb.cells[1:], start=1):
        for out in cell.get("outputs", []):
            if out.get("output_type") == "error":
                bad.append(f"cell {i}: {out['ename']}")
    if bad and must_pass:
        failed = True
    error = "; ".join(bad)
    n_fig = 0
    for cell in nb.cells:
        for out in cell.get("outputs", []):
            png = out.get("data", {}).get("image/png")
            if png:
                n_fig += 1
                with open(os.path.join(out_dir, f"figure_{n_fig:02d}.png"), "wb") as f:
                    f.write(base64.b64decode(png))
    code_cells = sum(c.cell_type == "code" for c in nb.cells) - 1
    rows.append((path, code_cells, n_fig, time.time() - start, error or "all cells ran"))

with open("results/summary.md", "w") as f:
    f.write("| Notebook | Code cells | Figures | Seconds | Cells that failed |\n|---|---|---|---|---|\n")
    for p, c, n, s, e in rows:
        f.write(f"| `{p}` | {c} | {n} | {s:.0f} | {e} |\n")
print(open("results/summary.md").read())
sys.exit(1 if failed else 0)

"""Water-table elevation below the crest and at mid-face (read-only).

For each completed main case and analysis time, the water table on
a vertical line is the lowest elevation, scanning upwards from the
base, at which the pressure head psi = h - z turns negative; this
excludes perched or surface saturation produced by the storm. Lines:
x = H cot(beta) (below the crest) and x = 200 m (between the
crest of every design and the far boundary at x = 300 m).

usage: python water_table.py RUN_DIR OUT_CSV
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np
from matplotlib.tri import LinearTriInterpolator, Triangulation

R = Path(sys.argv[1]).resolve()
H = 60.0
ZZ = np.linspace(-59.9, H, 1600)


def water_table(interp, x0):
    """Lowest psi = 0 crossing on x = x0, scanning upwards."""
    h = np.asarray(interp(np.full_like(ZZ, x0), ZZ).filled(np.nan))
    psi = h - ZZ
    neg = np.where(psi < 0)[0]
    if len(neg) == 0:
        return H
    i = neg[0]
    if i == 0:
        return np.nan
    return ZZ[i - 1] + (ZZ[i] - ZZ[i - 1]) * psi[i - 1] / (
        psi[i - 1] - psi[i])


rows = []
for f in sorted((R / "results" / "main").glob("v3_d*_s*.json")):
    if f.name.endswith(".partial.json"):
        continue
    c = json.loads(f.read_text())
    if c.get("stage") != "completed":
        continue
    beta = c["design"][0]
    hyd = np.load(f.with_name(f.stem + "_hydraulic.npz"))
    T = Triangulation(hyd["nodes"][:, 0], hyd["nodes"][:, 1],
                      hyd["tri"])
    row = dict(design=c["design_index"],
               scenario=c["scenario_index"])
    xc = H / np.tan(np.deg2rad(beta))
    for j, h in enumerate(hyd["heads"]):
        it = LinearTriInterpolator(T, h)
        row[f"wt_crest{j}"] = water_table(it, xc)
        row[f"wt_x200_{j}"] = water_table(it, 200.0)
    rows.append(row)
with open(sys.argv[2], "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
print(len(rows), "cases")

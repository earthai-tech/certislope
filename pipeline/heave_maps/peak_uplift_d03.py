"""Peak pit-floor uplift ratio of every d03 scenario (post-processing).

For each saved case results/main/v3_d03_sXXX_hydraulic.npz, computes
-(du/dz)/gamma per element at the 7 analysis times with the formulas
of fix_strict/lb_diag3.py and records the largest value inside the
pit-floor window x -20..40 m, z -15..15 m, and its frame.
Writes peak_uplift_d03.csv. No simulation.
"""
import sys
from pathlib import Path
import numpy as np
R = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(R / "fix_strict"))
from run_pit_case_v3 import constitutive, horizon, MAT
rows = []
for f in sorted((R / "results" / "main").glob("v3_d03_s*_hydraulic.npz")):
    s = int(f.name.split("_s")[1][:3])
    hyd = np.load(f); nodes, tri = hyd["nodes"], hyd["tri"]
    z = nodes[:, 1]; X = nodes[tri]; c = X.mean(1)
    m = (c[:, 0] > -20) & (c[:, 0] < 40) & (c[:, 1] > -15) & (c[:, 1] < 15)
    M = np.concatenate([np.ones((len(tri), 3, 1)), X], 2)
    best = (-np.inf, -1)
    for k, h in enumerate(hyd["heads"]):
        psi = h - z
        _, _, _, theta, se = constitutive(psi, horizon(z))
        u = 9.81 * se * psi
        gam = MAT["gamma_d"][horizon(c[:, 1])] + 9.81 * theta[tri].mean(1)
        coef = np.linalg.solve(M, u[tri][..., None])[..., 0]
        r = (-coef[:, 2] / gam)[m].max()
        if r > best[0]: best = (r, k)
    rows.append((s, best[0], best[1]))
np.savetxt("peak_uplift_d03.csv", np.array(rows), delimiter=",",
           fmt=["%d", "%.4f", "%d"], header="scenario,peak_ratio,frame",
           comments="")
print(len(rows), "cases")

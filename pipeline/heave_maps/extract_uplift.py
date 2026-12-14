"""Uplift ratio -(du/dz)/gamma per element at the 7 analysis times.

Post-processing only: reads the saved nodal heads of a case
(results/main/v3_dXX_sYYY_hydraulic.npz) and applies the same
formulas as fix_strict/lb_diag3.py (u = 9.81 Se psi; gamma =
gamma_d + 9.81 theta, element mean; linear u per triangle).
No Richards rerun, no FELA.
usage: python extract_uplift.py d03_s033 d03_s085
"""
import sys
from pathlib import Path
import numpy as np
R = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(R / "fix_strict"))
from run_pit_case_v3 import constitutive, horizon, MAT
for tag in sys.argv[1:]:
    hyd = np.load(R / "results" / "main" / f"v3_{tag}_hydraulic.npz")
    nodes, tri, times = hyd["nodes"], hyd["tri"], hyd["times_s"]
    z = nodes[:, 1]; X = nodes[tri]
    M = np.concatenate([np.ones((len(tri), 3, 1)), X], 2)
    U, RAT = [], []
    for h in hyd["heads"]:
        psi = h - z
        _, _, _, theta, se = constitutive(psi, horizon(z))
        u = 9.81 * se * psi
        gamma = MAT["gamma_d"][horizon(X.mean(1)[:, 1])] + 9.81 * theta[tri].mean(1)
        coef = np.linalg.solve(M, u[tri][..., None])[..., 0]
        U.append(u); RAT.append(-coef[:, 2] / gamma)
    U, RAT = np.array(U), np.array(RAT)
    k = int(RAT.max(1).argmax())
    np.savez_compressed(f"uplift_{tag}.npz", nodes=nodes, tri=tri, times_s=times,
                        u_kpa=U, ratio=RAT, peak_frame=k)
    print(tag, "peak frame", k, "max ratio per frame", np.round(RAT.max(1), 3).tolist())

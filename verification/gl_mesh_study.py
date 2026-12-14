"""Mesh study of the v3 limit-analysis bounds on the Griffiths and
Lane (1999) homogeneous 2:1 slope.

Slope height 15 m, angle arctan(1/2), c' = 15 kPa, phi' = 20 deg,
gamma = 20 kN/m3 (c'/(gamma H) = 0.05), dry, zero effective tensile
strength, associated flow. Domain x in [0, 60] m above the toe level
(base fixed, lateral rollers), as in ``computation/v2/bench_gl.py``.
Lower and upper bounds from ``v3/pit_fela.py`` (Clarabel), bisection
tolerance 0.005, for face mesh sizes 3, 2, 1.5, 1 and 0.75 m.
Reference value: about 1.4 (Griffiths and Lane 1999, one decimal).

Output: ``gl_mesh_study.csv`` next to this script.
usage: python gl_mesh_study.py
"""
import csv
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parent.parent)]
# optional extra site directory (appended, so installed numpy wins),
# e.g. a folder holding only the clarabel wheel
for extra in filter(None, [__import__("os").getenv("EXTRA_SITE")]):
    sys.path.append(extra)
import pit_fela as F  # noqa: E402  (v3 copy)
from pit_model import geometry  # noqa: E402

assert Path(F.__file__).parent == HERE.parent
rows = []
for size in (3.0, 2.0, 1.5, 1.0, 0.75):
    mesh = geometry(np.rad2deg(np.arctan(.5)), size,
                    bounds=(0., 60., 0.), H=15., interfaces=())
    nodes, tri = mesh["nodes"], mesh["tri"]
    ne = len(tri)
    t = time.time()
    res = F.bounds(
        nodes, tri, np.full(ne, 20.), np.full(ne, 15.),
        np.full(ne, 20.), np.zeros(len(nodes)), mesh["top_edges"],
        lambda x, z: np.isclose(z, 0.) & (x >= 0),
        lambda x, z: ((np.isclose(x, 0.) | np.isclose(x, 60.))
                      & ~np.isclose(z, 0.)),
        tol=.005, guess=(1.2, 1.6), tension=False)
    lo, up = res["lower"], res["upper"]
    rows.append(dict(h_m=size, n_elements=ne,
                     lb=lo["F_stable"], lb_infeasible=lo["F_infeasible"],
                     ub=up["F_mechanism"], ub_no_mech=up["F_no_mechanism"],
                     lb_status=";".join(map(str, set(lo["statuses"]))),
                     ub_status=";".join(map(str, set(up["statuses"]))),
                     runtime_s=round(time.time() - t, 1)))
    print(rows[-1], flush=True)
with open(HERE / "gl_mesh_study.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)

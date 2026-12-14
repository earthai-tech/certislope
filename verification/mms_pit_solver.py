"""Manufactured-solution test of the pit Richards solver (v3).

The test drives ``RichardsPit.step`` of ``pit_hydraulics_v3`` -- the
solver used in every case of the main study -- on the unit square,
for the retention parameters of each horizon. The exact pressure
head is

.. math::
   \\psi(x, z, t) = -2 + A \\sin(\\pi x) \\sin(\\pi z) r(t),
   \\qquad r(t) = 1 - e^{-t/T},

with :math:`A = 0.2` m and :math:`T = 21600` s (as in the
independent finite-volume verification). The source is

.. math::
   s = C(\\psi)\\,\\partial_t\\psi
       - K_s\\,[k_r'(\\psi)(\\psi_x^2 + \\psi_z(\\psi_z + 1))
       + k_r(\\psi)\\,\\nabla^2\\psi],

where :math:`C` is the solver's own capacity (including specific
storage) and :math:`k_r'` is evaluated by central differences. The
nodal source is lumped (area/3 per node), as the solver lumps
storage. All boundary nodes carry the exact head; there is no
atmospheric boundary, drain or well.

Spatial study: steady problem (:math:`r = 1`, one backward-Euler
step of 1e12 s), structured meshes with 8-64 squares per side.
Temporal study: 32 squares per side, 8-128 uniform steps to T;
orders from Cauchy differences of successive step sizes.

Output: ``mms_pit_solver.csv`` next to this script.
usage: python mms_pit_solver.py
"""
import csv
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parent.parent)]
import pit_hydraulics_v3 as P  # noqa: E402
from pit_model import MAT  # noqa: E402

A, T = 0.2, 21600.0
NAMES = ["Lateritic cover", "Upper saprolite", "Fissured saprolite",
         "Bedrock"]


def square_mesh(n, horizon):
    """Structured right-triangle mesh of the unit square."""
    s = np.linspace(0, 1, n + 1)
    X, Z = np.meshgrid(s, s)
    nodes = np.c_[X.ravel(), Z.ravel()]
    idx = np.arange((n + 1) ** 2).reshape(n + 1, n + 1)
    a, b = idx[:-1, :-1].ravel(), idx[:-1, 1:].ravel()
    c, d = idx[1:, :-1].ravel(), idx[1:, 1:].ravel()
    tri = np.r_[np.c_[a, b, d], np.c_[a, d, c]]
    co = nodes[tri]
    area = np.cross(co[:, 1] - co[:, 0], co[:, 2] - co[:, 0]) / 2
    grad = np.stack([
        np.stack([co[:, 1, 1] - co[:, 2, 1],
                  co[:, 2, 0] - co[:, 1, 0]], 1),
        np.stack([co[:, 2, 1] - co[:, 0, 1],
                  co[:, 0, 0] - co[:, 2, 0]], 1),
        np.stack([co[:, 0, 1] - co[:, 1, 1],
                  co[:, 1, 0] - co[:, 0, 0]], 1)], 1) \
        / (2 * area[:, None, None])
    return dict(nodes=nodes, tri=tri, area=area, grad=grad,
                material=np.full(len(tri), horizon),
                top_edges=np.zeros((0, 2), int),
                bounds=np.array([0.0, 1.0, 0.0]), beta=45.0)


def exact(x, z, t, steady):
    r = 1.0 if steady else 1 - np.exp(-t / T)
    return -2 + A * np.sin(np.pi * x) * np.sin(np.pi * z) * r


def source(x, z, t, h, steady):
    r = 1.0 if steady else 1 - np.exp(-t / T)
    psi = exact(x, z, t, steady)
    px = A * np.pi * np.cos(np.pi * x) * np.sin(np.pi * z) * r
    pz = A * np.pi * np.sin(np.pi * x) * np.cos(np.pi * z) * r
    lap = -2 * np.pi ** 2 * (psi + 2)
    pt = 0.0 if steady else (A * np.sin(np.pi * x) * np.sin(np.pi * z)
                             * np.exp(-t / T) / T)
    hh = np.full_like(psi, h, dtype=int)
    cap = P.constitutive(psi, hh)[1]
    kr = P.constitutive(psi, hh)[2]
    eps = 1e-6
    dkr = (P.constitutive(psi + eps, hh)[2]
           - P.constitutive(psi - eps, hh)[2]) / (2 * eps)
    ks = MAT["ks"][h]
    return cap * pt - ks * (dkr * (px * px + pz * (pz + 1)) + kr * lap)


def solve(n, h, steps, steady):
    mesh = square_mesh(n, h)
    model = P.RichardsPit(mesh, np.full(len(mesh["tri"]),
                                        MAT["ks"][h]))
    x, z = model.x, model.z
    bnd = (np.isclose(x, 0) | np.isclose(x, 1) | np.isclose(z, 0)
           | np.isclose(z, 1))
    model.lateral = bnd
    model.dirhead = exact(x, z, 0, steady) + z
    lump = np.bincount(mesh["tri"].ravel(),
                       weights=np.repeat(mesh["area"] / 3, 3),
                       minlength=len(x))
    head = -2 + z
    dt = 1e12 if steady else T / steps
    t = 0.0
    for _ in range(1 if steady else steps):
        t += dt
        model.rain_weights = lump * source(x, z, 0 if steady else t,
                                           h, steady)
        head, diag = model.step(head, dt, 1.0)
    psi = head - z
    return psi, exact(x, z, 0 if steady else T, steady), x, z


rows = []
for h, name in enumerate(NAMES):
    for n in (8, 16, 32, 64):
        psi, ex, *_ = solve(n, h, 1, True)
        rows.append(dict(material=name, study="space", n=n,
                         h_m=1 / n, steps="",
                         rmse_m=float(np.sqrt(np.mean((psi - ex) ** 2)))))
    prev = None
    for steps in (8, 16, 32, 64, 128):
        psi, ex, *_ = solve(32, h, steps, False)
        cauchy = (float(np.sqrt(np.mean((psi - prev) ** 2)))
                  if prev is not None else "")
        rows.append(dict(material=name, study="time", n=32,
                         h_m=1 / 32, steps=steps,
                         rmse_m=float(np.sqrt(np.mean((psi - ex) ** 2))),
                         cauchy_m=cauchy))
        prev = psi
    print(name, "done", flush=True)
keys = ["material", "study", "n", "h_m", "steps", "rmse_m", "cauchy_m"]
with open(HERE / "mms_pit_solver.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=keys)
    w.writeheader()
    w.writerows(rows)
for r in rows:
    print(r)

"""Diagnose FELA lower-bound solver failures on one hard case (frame 0 by default).
Read-only: loads results/main/<tag>.json + <tag>_hydraulic.npz, rebuilds the frame inputs exactly as
run_pit_case_v3.frame_bounds does, and tries LowerBound.margin at a few F with several Clarabel settings.
usage: python lb_diag.py --case results/main/v3_d00_s033.json --population population_main.npz [--frame 0]"""
import argparse, json, time
from pathlib import Path
import numpy as np, clarabel
import pit_fela as FL
from pit_model_v2 import graded_geometry
from pit_population_v2 import Population
from run_pit_case_v3 import designs_v3, constitutive, horizon, MAT

p = argparse.ArgumentParser(); p.add_argument("--case", type=Path, required=True)
p.add_argument("--population", type=Path, required=True); p.add_argument("--frame", type=int, default=0)
a = p.parse_args()
c = json.loads(a.case.read_text()); d, s = c["design_index"], c["scenario_index"]
beta = designs_v3()[d][0]; hs, gr, hm = c.get("h_surface", 2), c.get("grading", .5), c.get("h_max", 12)
hyd = np.load(a.case.with_name(a.case.stem + "_hydraulic.npz"))
m = graded_geometry(beta, hs, gr, hm); nodes, tri = m["nodes"], m["tri"]
assert nodes.shape == hyd["nodes"].shape and np.allclose(nodes, hyd["nodes"]), "mesh mismatch"
h = hyd["heads"][a.frame]; z = nodes[:, 1]; psi = h - z
_, _, _, theta, se = constitutive(psi, horizon(z)); u = 9.81 * se * psi
pop = Population(a.population); mat = pop.element_properties(s, nodes, tri)
cc, ph = FL.davis(mat["c"], mat["phi"], c.get("davis_psi", 0.0))
gamma = MAT["gamma_d"][horizon(nodes[tri].mean(1)[:, 1])] + 9.81 * theta[tri].mean(1)
print(json.dumps(dict(design=d, scenario=s, frame=a.frame, n_el=len(tri), c_min=float(cc.min()), c_max=float(cc.max()),
                      phi_min=float(ph.min()), phi_max=float(ph.max()), u_min=float(u.min()), u_max=float(u.max()),
                      gamma_min=float(gamma.min()), gamma_max=float(gamma.max()),
                      nonfinite=int((~np.isfinite(cc)).sum() + (~np.isfinite(ph)).sum() + (~np.isfinite(u)).sum()))), flush=True)
lb = FL.LowerBound(nodes, tri, gamma, m["top_edges"])
orig = FL._solve
variants = {"default": {}, "static_reg_1e-7": dict(static_regularization_constant=1e-7, iterative_refinement_max_iter=50),
            "tol_1e-7": dict(tol_gap_abs=1e-7, tol_gap_rel=1e-7, tol_feas=1e-7),
            "no_presolve": dict(presolve_enable=False), "no_equilibrate": dict(equilibrate_enable=False),
            "max_iter_2000": dict(max_iter=2000)}
for name, st in variants.items():
    FL._solve = lambda P, q, A, b, cones, settings=None, st=st: orig(P, q, A, b, cones, {**(settings or {}), **st})
    for F in (1.0, 1.3, 1.6):
        for tension in (True, False):
            t = time.perf_counter()
            try: r = lb.margin(cc, ph, u, F, tension=tension); out = dict(lam=r["lam"], status=r["status"])
            except Exception as e: out = dict(error=repr(e))
            print(json.dumps(dict(variant=name, F=F, tension=tension, s=round(time.perf_counter() - t, 1), **out)), flush=True)
FL._solve = orig

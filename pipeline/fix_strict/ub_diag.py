"""Upper-bound solver diagnostic on one frame: status, primal/dual objective and residuals under several Clarabel settings.
usage: python ub_diag.py --case results/main/v3_d00_s030.json --population population_main.npz --frame J [--h-surface 2] [--F 1.25 1.30]"""
import argparse, json, time
from pathlib import Path
import numpy as np, clarabel
import pit_fela as FL
from pit_model_v2 import graded_geometry
from pit_population_v2 import Population
from run_pit_case_v3 import designs_v3, constitutive, horizon, MAT, interpolate_head
p = argparse.ArgumentParser(); p.add_argument("--case", type=Path, required=True); p.add_argument("--population", type=Path, required=True)
p.add_argument("--frame", type=int, required=True); p.add_argument("--h-surface", type=float, default=2.); p.add_argument("--F", type=float, nargs="+", default=[1.25, 1.30])
p.add_argument("--variants", nargs="+", default=None)
a = p.parse_args(); c = json.loads(a.case.read_text()); d, s = c["design_index"], c["scenario_index"]
hyd = np.load(a.case.with_name(a.case.stem + "_hydraulic.npz"))
m = graded_geometry(designs_v3()[d][0], a.h_surface, .5, 12.); nodes, tri = m["nodes"], m["tri"]
h = hyd["heads"][a.frame] if nodes.shape == hyd["nodes"].shape and np.allclose(nodes, hyd["nodes"]) else interpolate_head(hyd["nodes"], hyd["tri"], hyd["heads"][a.frame], nodes)
z = nodes[:, 1]; psi = h - z; _, _, _, theta, se = constitutive(psi, horizon(z)); u = 9.81 * se * psi
mat = Population(a.population).element_properties(s, nodes, tri); cc, ph = FL.davis(mat["c"], mat["phi"], c.get("davis_psi", 0.0))
gamma = MAT["gamma_d"][horizon(nodes[tri].mean(1)[:, 1])] + 9.81 * theta[tri].mean(1)
xl, xr, zb = m["bounds"]
ub = FL.UpperBound(nodes, tri, gamma, lambda x, zz: np.isclose(zz, zb), lambda x, zz: (np.isclose(x, xl) | np.isclose(x, xr)) & ~np.isclose(zz, zb))
old_frame = c["frames"][a.frame] if "frames" in c else None
print(json.dumps(dict(case=a.case.name, frame=a.frame, h_surface=a.h_surface, n_el=len(tri), old_coarse_frame=None if old_frame is None else [old_frame["lower"], old_frame["upper"]])), flush=True)
V = {"default_1e-9": {}, "tol_1e-8": dict(tol_gap_abs=1e-8, tol_gap_rel=1e-8, tol_feas=1e-8),
     "tol_1e-7": dict(tol_gap_abs=1e-7, tol_gap_rel=1e-7, tol_feas=1e-7), "tol_1e-6": dict(tol_gap_abs=1e-6, tol_gap_rel=1e-6, tol_feas=1e-6),
     "maxit_3000": dict(max_iter=3000), "equil_50": dict(equilibrate_max_iter=50), "static_reg_1e-7": dict(static_regularization_constant=1e-7)}
names = a.variants or list(V)
orig = FL._solve; last = {}
def solve_once(P, q, A, b, cones, settings=None, st=None):
    sset = clarabel.DefaultSettings(); sset.verbose = False
    sset.tol_gap_abs = sset.tol_gap_rel = sset.tol_feas = 1e-9; sset.max_iter = 400
    for k, v in {**(settings or {}), **st}.items(): setattr(sset, k, v)
    sol = clarabel.DefaultSolver(P, q, A, b, cones, sset).solve(); last["sol"] = sol; return sol
for scale in (1.0, 0.01):                       # lambda is invariant to scaling c, gamma and u together
    ubs = FL.UpperBound(nodes, tri, gamma * scale, lambda x, zz: np.isclose(zz, zb), lambda x, zz: (np.isclose(x, xl) | np.isclose(x, xr)) & ~np.isclose(zz, zb)) if scale != 1 else ub
    for name in names:
        FL._solve = lambda P, q, A, b, cones, settings=None, st=V[name]: solve_once(P, q, A, b, cones, settings, st)
        for F in a.F:
            t = time.perf_counter(); r = ubs.margin(cc * scale, ph, u * scale, F, tension=True); sol = last["sol"]
            g = lambda k: (float(getattr(sol, k)) if hasattr(sol, k) else None)
            print(json.dumps(dict(scale=scale, variant=name, F=F, status=str(sol.status), obj=g("obj_val"), obj_dual=g("obj_val_dual"),
                                  r_prim=g("r_prim"), r_dual=g("r_dual"), iters=g("iterations"), s=round(time.perf_counter() - t, 1))), flush=True)
FL._solve = orig

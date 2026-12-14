"""Is the zero-tension LB infeasible because seepage (upward exit gradient) exceeds the buoyant weight somewhere?
With t0=0 the cutoff is homogeneous in (stress, lambda), so feasibility is all-or-nothing in lambda.
usage: python lb_diag3.py --case results/main/v3_d00_s033.json --population population_main.npz [--frame 0]"""
import argparse, json
from pathlib import Path
import numpy as np
import pit_fela as FL
from pit_model_v2 import graded_geometry
from pit_population_v2 import Population
from run_pit_case_v3 import designs_v3, constitutive, horizon, MAT
p = argparse.ArgumentParser(); p.add_argument("--case", type=Path, required=True)
p.add_argument("--population", type=Path, required=True); p.add_argument("--frame", type=int, default=0)
a = p.parse_args(); c = json.loads(a.case.read_text()); d, s = c["design_index"], c["scenario_index"]
m = graded_geometry(designs_v3()[d][0], c.get("h_surface", 2), c.get("grading", .5), c.get("h_max", 12))
nodes, tri = m["nodes"], m["tri"]; hyd = np.load(a.case.with_name(a.case.stem + "_hydraulic.npz"))
h = hyd["heads"][a.frame]; z = nodes[:, 1]; psi = h - z
_, _, _, theta, se = constitutive(psi, horizon(z)); u = 9.81 * se * psi
mat = Population(a.population).element_properties(s, nodes, tri); cc, ph = FL.davis(mat["c"], mat["phi"], c.get("davis_psi", 0.0))
gamma = MAT["gamma_d"][horizon(nodes[tri].mean(1)[:, 1])] + 9.81 * theta[tri].mean(1)
# element gradients of u (kPa/m): equilibrium of a no-tension body needs the upward pore-pressure gradient below the unit weight
X = nodes[tri]; ones = np.ones((len(tri), 3, 1)); M = np.concatenate([ones, X], 2)
coef = np.linalg.solve(M, u[tri][..., None])[..., 0]          # u = a + b x + c z
dudz = coef[:, 2]; dudx = coef[:, 1]; ratio = -dudz / gamma        # >1: upward seepage force exceeds total weight -> needs effective tension
cen = X.mean(1); order = np.argsort(-ratio)[:10]
print(json.dumps(dict(design=d, scenario=s, frame=a.frame, n_el=len(tri), max_ratio=float(ratio.max()), n_ratio_gt1=int((ratio > 1).sum()),
                      n_ratio_gt09=int((ratio > .9).sum()), max_abs_dudx_over_gamma=float((np.abs(dudx) / gamma).max()),
                      top10=[dict(x=round(float(cen[e, 0]), 1), z=round(float(cen[e, 1]), 1), ratio=round(float(ratio[e]), 3),
                                  u=[round(float(v), 1) for v in u[tri[e]]], area=round(float(abs(np.linalg.det(M[e])) / 2), 2)) for e in order])), flush=True)
lb = FL.LowerBound(nodes, tri, gamma, m["top_edges"])
r = lb.margin(cc * 1000, ph, u, 1.0, tension=True)
print(json.dumps(dict(test="LB tension, c x1000, F=1", lam=r["lam"], status=r["status"])), flush=True)
r = lb.margin(cc, ph, np.zeros_like(u), 1.0, tension=True)
print(json.dumps(dict(test="LB tension, u=0, F=1", lam=r["lam"], status=r["status"])), flush=True)

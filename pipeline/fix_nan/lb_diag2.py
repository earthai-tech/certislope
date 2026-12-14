"""Test: is the tension-cutoff LB infeasible because of positive pore pressure on free-surface nodes?
usage: python lb_diag2.py --case results/main/v3_d00_s033.json --population population_main.npz [--frame 0]"""
import argparse, json, time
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
top = np.unique(np.asarray(m["top_edges"]).ravel())
ut = u[top]; pos = top[ut > 0]
print(json.dumps(dict(design=d, scenario=s, frame=a.frame, n_top_nodes=len(top), top_u_max=float(ut.max()), top_psi_max=float(psi[top].max()),
                      n_top_u_pos=int(len(pos)), pos_nodes_xz=nodes[pos][:12].round(2).tolist(), pos_u=u[pos][:12].tolist())), flush=True)
uc = u.copy(); uc[top] = np.minimum(uc[top], 0.0)     # seepage face / ponding: no pore-pressure tension at a traction-free surface
lb = FL.LowerBound(nodes, tri, gamma, m["top_edges"])
for F in (1.0, 1.3, 1.6):
    t = time.perf_counter(); r = lb.margin(cc, ph, uc, F, tension=True)
    print(json.dumps(dict(test="LB tension, u clipped on top nodes", F=F, lam=r["lam"], status=r["status"], s=round(time.perf_counter() - t, 1))), flush=True)
t = time.perf_counter(); res = FL.bounds(nodes, tri, gamma, cc, ph, uc, m["top_edges"],
      lambda x, zz: np.isclose(zz, m["bounds"][2]),
      lambda x, zz: (np.isclose(x, m["bounds"][0]) | np.isclose(x, m["bounds"][1])) & ~np.isclose(zz, m["bounds"][2]),
      tol=.02, guess=(1.0, 1.8), which=("lower",))
print(json.dumps(dict(test="FL.bounds lower, clipped u", F_stable=res["lower"]["F_stable"], F_infeasible=res["lower"]["F_infeasible"],
                      s=round(time.perf_counter() - t, 1), frame_ub_saved=c.get("completed", [{}])[0].get("upper") if c.get("completed") else None)), flush=True)

"""Post-processing statistics for the Results section (read-only).

Reads the case JSONs and stored nodal heads of the v3 main study,
the refined and strict-audit JSONs, and writes three CSV tables:

cases_stats.csv   one row per main case: coarse bounds, runtimes,
                  water balance, drift, delivered pump fraction,
                  relaxed steps, seepage-face height, water-table
                  elevation at the crest, drain discharge, per
                  analysis time where relevant.
frames_refined.csv one row per refined frame: coarse and refined
                  lower bound, mesh sizes and solve runtimes.
runs_refined.csv  one row per refined/audit run: stage, elapsed.

No Richards or limit-analysis solve is run.

usage: python paper_stats.py RUN_DIR OUT_DIR
"""
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np
from matplotlib.tri import LinearTriInterpolator, Triangulation

R = Path(sys.argv[1]).resolve()
OUT = Path(sys.argv[2]).resolve()
OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(R / "fix_strict"))
from pit_devices_v3 import device_weights  # noqa: E402

H = 60.0


def fin(v):
    return v is not None and v == v and not math.isinf(v)


def mesh_dict(nodes, tri, beta):
    """Element gradients and centres as built in pit_model.geometry."""
    c = nodes[tri]
    area = np.cross(c[:, 1] - c[:, 0], c[:, 2] - c[:, 0]) / 2
    grad = np.stack([
        np.stack([c[:, 1, 1] - c[:, 2, 1], c[:, 2, 0] - c[:, 1, 0]], 1),
        np.stack([c[:, 2, 1] - c[:, 0, 1], c[:, 0, 0] - c[:, 2, 0]], 1),
        np.stack([c[:, 0, 1] - c[:, 1, 1], c[:, 1, 0] - c[:, 0, 0]], 1),
    ], 1) / (2 * area[:, None, None])
    return dict(nodes=nodes, tri=tri, grad=grad,
                centres=c.mean(1), beta=beta)


def face_nodes(nodes, beta):
    """Nodes on the inclined face (0 < z < H, on z = x tan beta)."""
    x, z = nodes[:, 0], nodes[:, 1]
    on = np.isclose(z, x * np.tan(np.deg2rad(beta)), atol=1e-6)
    return on & (z > 1e-6) & (z < H - 1e-6)


def wt_at(interp, x0, ztop):
    """Highest elevation with psi >= 0 on the vertical x = x0."""
    zz = np.linspace(-60.0, ztop, 1201)
    h = np.asarray(interp(np.full_like(zz, x0), zz).filled(np.nan))
    psi = h - zz
    ok = np.where(psi >= 0)[0]
    if len(ok) == 0:
        return np.nan
    i = ok[-1]
    if i + 1 >= len(zz) or not np.isfinite(psi[i + 1]):
        return zz[i]
    return zz[i] + (zz[i + 1] - zz[i]) * psi[i] / (psi[i] - psi[i + 1])


rows = []
wcache = {}
for f in sorted((R / "results" / "main").glob("v3_d*_s*.json")):
    if f.name.endswith(".partial.json"):
        continue
    c = json.loads(f.read_text())
    if c.get("stage") != "completed":
        continue
    beta, L, q = c["design"]
    fr = c["frames"]
    lb = [x["lower"] if fin(x["lower"]) else np.nan for x in fr]
    ub = [x["upper"] if fin(x["upper"]) else np.nan for x in fr]
    lbt = sum(a.get("lb_runtime_s", 0) for x in fr for a in x["adapt"])
    ubt = sum(a.get("ub_runtime_s", 0) for x in fr for a in x["adapt"])
    ss = c.get("solver_stats", {})
    row = dict(
        design=c["design_index"], scenario=c["scenario_index"],
        beta=beta, L=L, q=q, level=c["seasonal_level_m"],
        lb_min=np.nanmin(lb) if np.isfinite(lb).any() else np.nan,
        lb_argmin=int(np.nanargmin(lb)) if np.isfinite(lb).any()
        else -1,
        nan_lb=int(np.isnan(lb).sum()),
        ub_min=np.nanmin(ub), elapsed_h=c["elapsed_s"] / 3600,
        lb_h=lbt / 3600, ub_h=ubt / 3600,
        n_el=fr[0]["adapt"][0]["n_elements"],
        wb=c["relative_water_balance_residual"],
        drift_last=c["spinup_drift_m"][-1],
        pump_spin=c.get("pump_delivered_fraction_spinup"),
        pump_event=c.get("pump_delivered_fraction_event"),
        relaxed=ss.get("relaxed_steps_spinup", 0)
        + ss.get("relaxed_steps_event", 0),
        steps=ss.get("steps_spinup", 0) + ss.get("steps_event", 0),
    )
    for j in range(7):
        row[f"lb{j}"] = lb[j]
    hyd = np.load(f.with_name(f.stem + "_hydraulic.npz"))
    nodes, tri, heads = hyd["nodes"], hyd["tri"], hyd["heads"]
    z = nodes[:, 1]
    face = face_nodes(nodes, beta)
    key = (beta, L, q, len(nodes), float(nodes.sum()))
    if L and key not in wcache:
        wcache[key] = device_weights(mesh_dict(nodes, tri, beta),
                                     L, q)[1]
    xc = H / np.tan(np.deg2rad(beta))
    T = Triangulation(nodes[:, 0], nodes[:, 1], tri)
    for j, h in enumerate(heads):
        psi = h - z
        sat = face & (psi > -1e-3)
        row[f"seep{j}"] = z[sat].max() if sat.any() else 0.0
        row[f"wtc{j}"] = wt_at(LinearTriInterpolator(T, h), xc, H)
        row[f"qd{j}"] = (float(np.sum(wcache[key]
                                      * np.maximum(psi, 0)))
                         if L else 0.0)
    rows.append(row)

with open(OUT / "cases_stats.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)

fr_rows, run_rows = [], []
for sub in ("refined", "audit_strict_refined", "audit_strict_coarse"):
    for f in sorted((R / "results" / sub).glob("*_refined.json")):
        r = json.loads(f.read_text())
        run_rows.append(dict(
            folder=sub, case=f.name.replace("_refined.json", ""),
            stage=r.get("stage"), elapsed_h=r.get("elapsed_s", 0)
            / 3600, h_surface=r.get("h_surface"),
            n_frames_refined=sum(bool(x.get("refined"))
                                 for x in r.get("frames", [])),
            job=r.get("slurm_job_id")))
        for x in r.get("frames", []):
            if not x.get("refined"):
                continue
            rr = x.get("refined_result", {})
            ad = rr.get("adapt", [])
            co = x.get("coarse", [np.nan, np.nan])
            fr_rows.append(dict(
                folder=sub, case=run_rows[-1]["case"],
                stage=r.get("stage"), frame=x["frame"],
                coarse_lb=co[0], coarse_ub=co[1],
                lb_l0=ad[0]["lower"] if ad else np.nan,
                lb_final=rr.get("lower", np.nan),
                n_el_l0=ad[0]["n_elements"] if ad else np.nan,
                n_el_l1=ad[1]["n_elements"] if len(ad) > 1
                else np.nan,
                lb_s_l0=ad[0].get("lb_runtime_s") if ad else np.nan,
                ub_s_l0=ad[0].get("ub_runtime_s") if ad else np.nan,
                lb_s_l1=ad[1].get("lb_runtime_s") if len(ad) > 1
                else np.nan,
                ub_s_l1=ad[1].get("ub_runtime_s") if len(ad) > 1
                else np.nan,
                frame_s=rr.get("runtime_s", np.nan)))
for name, rr in (("frames_refined.csv", fr_rows),
                 ("runs_refined.csv", run_rows)):
    with open(OUT / name, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rr[0]))
        w.writeheader()
        w.writerows(rr)
print(len(rows), "cases;", len(fr_rows), "refined frames;",
      len(run_rows), "refined runs")

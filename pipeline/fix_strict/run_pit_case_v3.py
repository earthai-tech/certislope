"""Version-3 design/scenario simulation (recalibrated benchmark).

Changes from v2 (v2 is left unchanged for archived results):
- groundwater-control devices in the fissured saprolite (pit_devices_v3) and a
  drain that acts where pore pressure is positive (pit_hydraulics_v3);
- each scenario carries a seasonal (wet-season) groundwater level H_s at the far
  boundary, H_s ~ U(45, 55) m (crest at 60 m), drawn from an independent seeded
  stream so the v2 KL fields and storm forcing are reused unchanged;
- 30-year spin-up at a mean recharge, then the 30-day antecedent and the storm;
- head-limited pumping well (delivery tapers to zero as the screen desaturates;
  delivered fractions are recorded);
- Davis (1968) reduced strengths (dilation psi, default 0) before the FELA bounds,
  so the associated-flow bounds emulate non-associated (zero-dilation) soil.

The margin of each frame is the interval [LB - F_req, UB - F_req]; a frame is
classified only if both bounds lie on the same side of F_req, otherwise it is
refined adaptively (upper-bound dissipation indicator) up to `max_adapt` times.
No unresolved value is replaced by a point estimate.
"""
from __future__ import annotations
import argparse, hashlib, json, os, time, traceback
from pathlib import Path
import numpy as np
from pit_model import designs, horizon, MAT
from pit_model_v2 import graded_geometry, refine_by_indicator
from pit_population_v2 import Population
from pit_hydraulics_v3 import RichardsPit, rainfall, constitutive
from pit_model import surface
import pit_fela as FL

F_REQ = 1.30
SOURCES = ["pit_model.py", "pit_model_v2.py", "pit_hydraulics_v3.py", "pit_devices_v3.py", "pit_population_v2.py",
           "pit_fela.py", "run_pit_case_v3.py"]
WT_RANGE = (45.0, 55.0); WT_SEED = 271828; RECHARGE = 6e-9   # m/s (~190 mm/yr, humid-tropical saprolite)


def designs_v3():
    """Recalibrated design grid (2026-12-07 calibration, jobs 107966/108002): angles
    25/30/35 deg so that FS=1.30 lies inside the design space. The drain is the main
    control (0/15/30/45 m); one head-limited pump level (5e-6 m2/s) is kept because the
    well delivers only 15-80% of its rate depending on the seasonal level. 3x4x2 = 24 designs."""
    return np.array([(b, L, q) for b in [25., 30., 35.] for L in [0., 15., 30., 45.] for q in [0., 5e-6]])


def seasonal_level(n, index, seed=WT_SEED, lo=WT_RANGE[0], hi=WT_RANGE[1]):
    """Wet-season far-boundary groundwater level of scenario `index` (independent stream)."""
    return float(lo + (hi - lo) * np.random.default_rng(seed).uniform(size=n)[index])


def interpolate_head(src_nodes, src_tri, head, dst_points):
    from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator
    lin = LinearNDInterpolator(src_nodes, head)(dst_points)
    bad = ~np.isfinite(lin)
    if bad.any(): lin[bad] = NearestNDInterpolator(src_nodes, head)(dst_points[bad])
    return lin


def frame_bounds(mesh, head_nodes, head_mesh, head, pop, scenario, tol, max_adapt, guess, dilation=0.0):
    """FELA bounds on `mesh` with hydraulic head interpolated from the flow mesh."""
    history = []; m = mesh
    for level in range(max_adapt + 1):
        nodes, tri = m["nodes"], m["tri"]
        h = head if (nodes.shape == head_nodes.shape and np.allclose(nodes, head_nodes)) else interpolate_head(head_nodes, head_mesh, head, nodes)
        z = nodes[:, 1]; psi = h - z
        _, _, _, theta, se = constitutive(psi, horizon(z))
        u = 9.81 * se * psi
        mat = pop.element_properties(scenario, nodes, tri)
        if dilation is not None: mat["c"], mat["phi"] = FL.davis(mat["c"], mat["phi"], dilation)
        gamma = MAT["gamma_d"][horizon(nodes[tri].mean(1)[:, 1])] + 9.81 * theta[tri].mean(1)
        xl, xr, zb = m["bounds"]
        fixed = lambda x, zz: np.isclose(zz, zb)
        roll = lambda x, zz: (np.isclose(x, xl) | np.isclose(x, xr)) & ~np.isclose(zz, zb)
        t = time.perf_counter()
        res = FL.bounds(nodes, tri, gamma, mat["c"], mat["phi"], u, m["top_edges"], fixed, roll, tol=tol, guess=guess)
        lb = res["lower"]["F_stable"]; ub = res["upper"]["F_mechanism"]
        history.append(dict(level=level, n_elements=int(len(tri)), lower=lb, upper=ub,
                            lb_runtime_s=res["lower"]["runtime_s"], ub_runtime_s=res["upper"]["runtime_s"],
                            lb_statuses=res["lower"]["statuses"], ub_statuses=res["upper"]["statuses"],
                            lb_trace=res["lower"]["trace"], ub_trace=res["upper"]["trace"]))
        resolved = (lb >= F_REQ) or (ub < F_REQ)
        if resolved or level == max_adapt:
            return dict(lower=lb, upper=ub, resolved=bool(resolved), adapt=history, runtime_s=time.perf_counter() - t)
        # adaptive refinement from the collapse mechanism at F slightly above UB
        ub_model = FL.UpperBound(nodes, tri, gamma, fixed, roll)
        sol = ub_model.margin(mat["c"], mat["phi"], u, ub)
        ind = FL.element_dissipation(ub_model, sol["x"], mat["c"], mat["phi"])
        m = refine_by_indicator(m, np.maximum(ind, 0), fraction=0.2, factor=0.25)
        guess = (max(lb - 0.02, 0.3) if np.isfinite(lb) else guess[0], ub + 0.02 if np.isfinite(ub) else guess[1])


def run(population, design, scenario, out, h_surface=.5, grading=.3, h_max=8., tol=.01, max_adapt=1,
        spinup_years=30, psi=0.0, override=None, level=None):
    """`override`=(beta, L, q) and `level` (m) replace the design table / sampled level (calibration only)."""
    out = Path(out); out.mkdir(parents=True, exist_ok=True); tick = time.perf_counter()
    tag = f"v3_d{design:02d}_s{scenario:03d}" if override is None else f"v3cal_b{override[0]:g}_L{override[1]:g}_q{override[2]:g}_H{level:g}_s{scenario:03d}"; status = out / f"{tag}.json"
    def record(stage, **kw):
        payload = dict(stage=stage, design_index=design, scenario_index=scenario, elapsed_s=time.perf_counter() - tick,
                       slurm_job_id=os.getenv("SLURM_JOB_ID"), h_surface=h_surface, grading=grading, h_max=h_max,
                       fs_tolerance=tol, spinup_years=spinup_years, davis_psi=psi, **kw)
        tmp = status.with_suffix(".partial.json")
        tmp.write_text(json.dumps(payload, indent=2, default=lambda x: x.tolist() if isinstance(x, np.ndarray) else str(x)))
        tmp.replace(status); print(json.dumps({k: payload[k] for k in ("stage", "elapsed_s") }), flush=True)
    try:
        beta, L, q = override if override is not None else designs_v3()[design]
        mesh = graded_geometry(beta, h_surface, grading, h_max)
        pop = Population(population)
        mat = pop.element_properties(scenario, mesh["nodes"], mesh["tri"])
        P, D, alpha, A = pop.data["forcing"][scenario]
        H = (float(level) if level is not None else
             float(pop.data["level"][scenario]) if "level" in pop.data.files else   # main population: own stream
             seasonal_level(len(pop.data["forcing"]), scenario))                     # pilot population
        flow = RichardsPit(mesh, mat["ks"], L, q, heads=(-5., H))
        record("spinup", n_elements=len(mesh["tri"]), forcing=[P, D, alpha, A], seasonal_level_m=H)
        # Spin-up: constant mean recharge with the seasonal far-boundary level until the
        # head field stops drifting; drift of the last 5 years is recorded.
        x = mesh["nodes"][:, 0]; year = 365 * 86400.
        head = np.minimum(-5 + (H + 5) * (x + 120) / 420, surface(x, beta))
        head, _, sp0 = flow.march(head, (spinup_years - 5) * year, lambda t: RECHARGE, [(spinup_years - 5) * year],
                                dtmax=30 * 86400., dt0=86400., dtmin=.1)
        drift = []; spin_steps = list(sp0["steps"])
        for yr in range(5):
            head0 = head.copy()
            head, _, last_year = flow.march(head, year, lambda t: RECHARGE, [year], dtmax=30 * 86400., dt0=86400., dtmin=.1)
            spin_steps += last_year["steps"]
            drift.append(float(np.max(np.abs(head - head0))))
        head, _, ante = flow.march(head, 30 * 86400., lambda t: A / 1000 / (30 * 86400.), [30 * 86400.], dtmax=21600., dt0=3600., dtmin=.1)
        duration = D * 3600.; end = duration + 48 * 3600.
        times = sorted(set([0., alpha * duration, duration / 2, duration, duration + 6 * 3600, duration + 24 * 3600, end]))
        def delivered(steps):
            req = sum(s["dt_s"] * s.get("pump_requested_m2_s", 0.) for s in steps)
            return None if req == 0 else sum(s["dt_s"] * s["pump_m2_s"] for s in steps) / req
        record("event_flow", spinup_drift_m=drift, pump_delivered_fraction_spinup=delivered(last_year["steps"]))
        _, snaps, event = flow.march(head, end, rainfall(P, D, alpha), times, dtmax=1800., dt0=600., dtmin=.1)
        np.savez_compressed(out / f"{tag}_hydraulic.npz", nodes=mesh["nodes"], tri=mesh["tri"], times_s=np.array(times),
                            heads=np.array([snaps[t] for t in times]))
        frames_out = []; guess = (1.0, 1.8)
        for j, t in enumerate(times):
            record("mechanics", frame=j, completed=frames_out)
            r = frame_bounds(mesh, mesh["nodes"], mesh["tri"], snaps[t], pop, scenario, tol, max_adapt, guess, psi)
            r["time_s"] = t; frames_out.append(r)
            guess = (max(r["lower"] - 0.05, .3) if np.isfinite(r["lower"]) else guess[0],
                     r["upper"] + 0.05 if np.isfinite(r["upper"]) else guess[1])
        lows = np.array([f["lower"] for f in frames_out]); ups = np.array([f["upper"] for f in frames_out])
        # a frame whose lower bound failed (NaN) leaves the case lower bound unknown: NaN, never "safe"
        min_interval = [float(np.min(lows)), float(np.nanmin(ups))]
        sign_resolved = bool(min_interval[0] >= F_REQ or min_interval[1] < F_REQ)
        hist = ante["steps"] + event["steps"]
        res = sum(s["balance_residual_m2"] for s in hist)
        thr = sum(s["dt_s"] * (abs(s["lateral_in_m2_s"]) + s["rain_m2_s"] + s["runoff_m2_s"] + s["pump_m2_s"] + s["drain_m2_s"]) for s in hist)
        record("completed", design=[beta, L, q], seasonal_level_m=H, times_s=times, frames=frames_out, min_fs_interval=min_interval,
               margin_interval=[min_interval[0] - F_REQ, min_interval[1] - F_REQ], sign_resolved=sign_resolved,
               antecedent_interval=[frames_out[0]["lower"], frames_out[0]["upper"]],
               relative_water_balance_residual=abs(res) / max(thr, 1e-30),
               spinup_drift_m=drift, pump_delivered_fraction_spinup=delivered(last_year["steps"]),
               pump_delivered_fraction_event=delivered(hist),
               solver_stats=dict(
                   relaxed_steps_spinup=sum(bool(s.get("relaxed_tolerance")) for s in spin_steps), steps_spinup=len(spin_steps),
                   relaxed_steps_event=sum(bool(s.get("relaxed_tolerance")) for s in hist), steps_event=len(hist),
                   max_step_volume_error_event_m2=max((abs(s["balance_residual_m2"]) for s in hist), default=0.),
                   rejected_steps_event=ante["rejected_steps"] + event["rejected_steps"]),
               source_hashes={n: hashlib.sha256(Path(__file__).with_name(n).read_bytes()).hexdigest() for n in SOURCES},
               model="v3: v2 + saprolite devices, seasonal groundwater level, 30-yr spin-up, Davis-reduced FELA bounds")
    except Exception as e:
        record("failed", error=str(e), traceback=traceback.format_exc()); raise


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--population", type=Path, required=True); p.add_argument("--design", type=int, required=True)
    p.add_argument("--scenario", type=int, required=True); p.add_argument("--out", type=Path, required=True)
    p.add_argument("--h-surface", type=float, default=.5); p.add_argument("--grading", type=float, default=.3)
    p.add_argument("--h-max", type=float, default=8.); p.add_argument("--tol", type=float, default=.01)
    p.add_argument("--max-adapt", type=int, default=1); p.add_argument("--spinup-years", type=int, default=30)
    p.add_argument("--psi", type=float, default=0.0, help="Davis dilation angle (deg); negative disables")
    p.add_argument("--override", type=float, nargs=3, default=None, metavar=("BETA", "L", "Q"))
    p.add_argument("--level", type=float, default=None, help="fixed seasonal level (m), calibration only")
    a = p.parse_args()
    run(a.population, a.design, a.scenario, a.out, a.h_surface, a.grading, a.h_max, a.tol, a.max_adapt, a.spinup_years, None if a.psi < 0 else a.psi, a.override, a.level)

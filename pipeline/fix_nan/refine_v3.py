"""Refine undecided v3 cases: recompute FELA bounds on a finer graded mesh (default 1 m
surface size, one adaptive pass) for every frame whose lower bound is below F_REQ, using the
heads saved in <tag>_hydraulic.npz. Frames already above F_REQ keep their coarse bounds,
which remain valid (LB is a rigorous lower bound on any mesh)."""
import argparse, hashlib, json, os, time, traceback
from pathlib import Path
import numpy as np
from pit_model_v2 import graded_geometry
from pit_population_v2 import Population
from run_pit_case_v3 import frame_bounds, designs_v3, F_REQ

SOURCES = ["refine_v3.py", "run_pit_case_v3.py", "pit_fela.py", "pit_model_v2.py", "pit_population_v2.py"]


def refine(case_json, population, out, h_surface=1., grading=.5, h_max=12., tol=.01, max_adapt=1, order="time"):
    case = json.loads(Path(case_json).read_text())
    if case["stage"] != "completed": raise ValueError(f"{case_json} is not completed")
    tag = Path(case_json).stem; out = Path(out); out.mkdir(parents=True, exist_ok=True)
    status = out / f"{tag}_refined.json"; tick = time.perf_counter()
    def record(stage, **kw):
        d = dict(stage=stage, source_case=str(case_json), design_index=case["design_index"], scenario_index=case["scenario_index"],
                 h_surface=h_surface, grading=grading, h_max=h_max, fs_tolerance=tol, max_adapt=max_adapt,
                 slurm_job_id=os.getenv("SLURM_JOB_ID"), elapsed_s=time.perf_counter() - tick, **kw)
        tmp = status.with_suffix(".partial.json"); tmp.write_text(json.dumps(d, indent=2, default=lambda x: x.tolist() if isinstance(x, np.ndarray) else str(x)))
        tmp.replace(status); print(json.dumps({k: d[k] for k in ("stage", "elapsed_s")}), flush=True)
    try:
        hyd = np.load(Path(case_json).with_name(f"{tag}_hydraulic.npz"))
        beta = case["design"][0]; psi = case.get("davis_psi", 0.0)
        mesh = graded_geometry(beta, h_surface, grading, h_max)
        pop = Population(population); s = case["scenario_index"]
        frames = []
        idx = list(range(len(case["frames"])))
        if order == "ub":      # most critical frame first (lowest coarse upper bound): a failure is proven as early as possible
            idx.sort(key=lambda j: (case["frames"][j]["upper"] if np.isfinite(case["frames"][j]["upper"]) else np.inf))
        for j in idx:
            f = case["frames"][j]
            if f["lower"] >= F_REQ:
                frames.append(dict(frame=j, lower=f["lower"], upper=f["upper"], refined=False)); continue
            record("mechanics", frame=j, completed=frames)
            r = frame_bounds(mesh, hyd["nodes"], hyd["tri"], hyd["heads"][j], pop, s, tol, max_adapt,
                             (max(f["lower"] - .05, .3) if np.isfinite(f["lower"]) else 1.0, f["upper"] + .05 if np.isfinite(f["upper"]) else 1.8), psi)
            # keep the tighter of coarse and refined bounds (both are rigorous)
            frames.append(dict(frame=j, lower=float(np.fmax(r["lower"], f["lower"])), upper=float(np.fmin(r["upper"], f["upper"])),
                               refined=True, refined_result=r, coarse=[f["lower"], f["upper"]]))
            if frames[-1]["upper"] < F_REQ: break          # failure proven; later frames cannot change it
        lo = float(np.min([f["lower"] for f in frames])); hi = float(np.nanmin([f["upper"] for f in frames]))
        verdict = "fail" if hi < F_REQ else "safe" if lo >= F_REQ else "undecided"
        record("completed", frames=frames, min_fs_interval=[lo, hi], verdict=verdict, n_elements_base=len(mesh["tri"]),
               source_hashes={n: hashlib.sha256(Path(__file__).with_name(n).read_bytes()).hexdigest() for n in SOURCES})
    except Exception as e:
        record("failed", error=str(e), traceback=traceback.format_exc()); raise


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--case", type=Path, help="completed case JSON"); p.add_argument("--list", type=Path, help="file of case JSON paths")
    p.add_argument("--index", type=int, default=None, help="line of --list (default SLURM_ARRAY_TASK_ID)")
    p.add_argument("--population", type=Path, required=True); p.add_argument("--out", type=Path, required=True)
    p.add_argument("--h-surface", type=float, default=1.); p.add_argument("--grading", type=float, default=.5)
    p.add_argument("--h-max", type=float, default=12.); p.add_argument("--tol", type=float, default=.01)
    p.add_argument("--max-adapt", type=int, default=1)
    p.add_argument("--order", choices=["time", "ub"], default="time", help="frame order; 'ub' = lowest coarse UB first")
    a = p.parse_args()
    case = a.case or Path(a.list.read_text().split()[a.index if a.index is not None else int(os.environ["SLURM_ARRAY_TASK_ID"])])
    refine(case, a.population, a.out, a.h_surface, a.grading, a.h_max, a.tol, a.max_adapt, a.order)

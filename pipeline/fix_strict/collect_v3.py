"""Collect v3 study results: per-case verdict (refined verdict where available), per-design
safe/fail/undecided counts, failure-probability bracket [fails/N, (fails+undecided)/N] with
Clopper-Pearson 95% limits on each end, and solver-health totals."""
import argparse, csv, json
from collections import defaultdict
from pathlib import Path
from scipy.stats import beta as B

F_REQ = 1.30


def cp(k, n, a=.05):
    lo = 0. if k == 0 else B.ppf(a / 2, k, n - k + 1); hi = 1. if k == n else B.ppf(1 - a / 2, k + 1, n - k)
    return float(lo), float(hi)


def verdict(lo, hi): return "fail" if hi < F_REQ else "safe" if lo >= F_REQ else "undecided"


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("--results", type=Path, required=True)
    p.add_argument("--refined", type=Path, default=None); p.add_argument("--out", type=Path, required=True)
    p.add_argument("--target", type=float, default=.10)
    a = p.parse_args(); cases, missing, health = [], [], defaultdict(float)
    for f in sorted(a.results.glob("v3_d*_s*.json")):
        if f.name.endswith(".partial.json"): continue
        c = json.loads(f.read_text())
        if c["stage"] != "completed": missing.append((f.name, c["stage"])); continue
        lo, hi = c["min_fs_interval"]; src = "coarse"
        nan_lb_frames = sum(1 for fr in c.get("frames", []) if not (fr["lower"] == fr["lower"]))
        if nan_lb_frames: lo = float("nan")                  # lower bound unknown in at least one frame
        r = a.refined / f"{f.stem}_refined.json" if a.refined else None
        if r and r.exists() and json.loads(r.read_text())["stage"] == "completed":
            rj = json.loads(r.read_text()); lo, hi = rj["min_fs_interval"]; src = "refined"
            nan_lb_frames = sum(1 for fr in rj.get("frames", []) if not (fr["lower"] == fr["lower"]))
            if nan_lb_frames: lo = float("nan")
        st = c.get("solver_stats", {})
        for k, v in st.items():
            health[k] = max(health[k], v) if k.startswith("max") else health[k] + v
        cases.append(dict(design=c["design_index"], scenario=c["scenario_index"], beta=c["design"][0], L=c["design"][1],
                          q=c["design"][2], level_m=round(c["seasonal_level_m"], 3), lower=lo, upper=hi, bounds=src,
                          verdict=verdict(lo, hi), nan_lb_frames=nan_lb_frames, water_balance=c["relative_water_balance_residual"],
                          relaxed_steps=st.get("relaxed_steps_spinup", 0) + st.get("relaxed_steps_event", 0),
                          runtime_h=round(c["elapsed_s"] / 3600, 2)))
    a.out.mkdir(parents=True, exist_ok=True)
    with open(a.out / "cases.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(cases[0])); w.writeheader(); w.writerows(cases)
    by = defaultdict(list)
    for c in cases: by[c["design"]].append(c)
    rows = []
    for d in sorted(by):
        cs = by[d]; n = len(cs); nf = sum(c["verdict"] == "fail" for c in cs); nu = sum(c["verdict"] == "undecided" for c in cs)
        lo_ci, hi_ci = cp(nf, n)[0], cp(nf + nu, n)[1]
        rows.append(dict(design=d, beta=cs[0]["beta"], L=cs[0]["L"], q=cs[0]["q"], n=n, safe=n - nf - nu, fail=nf,
                         undecided=nu, pf_lower=nf / n, pf_upper=(nf + nu) / n, pf_lower_cp95=round(lo_ci, 4),
                         pf_upper_cp95=round(hi_ci, 4),
                         feasible=("yes" if hi_ci <= a.target else "no" if lo_ci > a.target else "unresolved")))
    with open(a.out / "designs.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    summary = dict(cases=len(cases), not_completed=missing, target_pf=a.target, solver_health=dict(health),
                   max_water_balance=max(c["water_balance"] for c in cases))
    (a.out / "summary.json").write_text(json.dumps(summary, indent=2)); print(json.dumps(summary, indent=2))
    for r in rows: print(r)

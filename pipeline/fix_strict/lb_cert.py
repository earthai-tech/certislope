"""One-sided (lower-bound) certification table. A case is certified safe iff every frame has a lower bound >= F_REQ,
taking per frame the best rigorous LB available (coarse main; refined or strict-audit LB when completed). Everything else is
'not certified'. Old upper bounds (AlmostSolved, not certified) are reported only as an estimate of failure.
usage: python lb_cert.py --main results/main --extra results/refined results/audit_strict_refined results/audit_strict_coarse --out DIR"""
import argparse, csv, json, math
from collections import defaultdict
from pathlib import Path
from scipy.stats import beta as B
F_REQ = 1.30
def cp(k, n, a=.05):
    lo = 0. if k == 0 else B.ppf(a / 2, k, n - k + 1); hi = 1. if k == n else B.ppf(1 - a / 2, k + 1, n - k); return float(lo), float(hi)
fin = lambda v: v is not None and v == v and not math.isinf(v)
p = argparse.ArgumentParser(); p.add_argument("--main", type=Path, required=True); p.add_argument("--extra", type=Path, nargs="*", default=[])
p.add_argument("--out", type=Path, required=True); p.add_argument("--target", type=float, default=.10); a = p.parse_args()
best = defaultdict(dict)                                  # (tag) -> frame -> best LB from refined/audit runs
for d in a.extra:
    for f in d.glob("*_refined.json"):
        r = json.loads(f.read_text())
        if r.get("stage") != "completed": continue
        tag = f.name.replace("_refined.json", "")
        for fr in r["frames"]:
            lb = fr.get("refined_result", {}).get("lower") if fr.get("refined") else None
            if fin(lb): best[tag][fr["frame"]] = max(best[tag].get(fr["frame"], -1), lb)
rows, by = [], defaultdict(list)
for f in sorted(a.main.glob("v3_d*_s*.json")):
    if f.name.endswith(".partial.json"): continue
    c = json.loads(f.read_text())
    if c["stage"] != "completed": continue
    lbs = []
    for j, fr in enumerate(c["frames"]):
        lb = fr["lower"] if fin(fr["lower"]) else -1
        lbs.append(max(lb, best[f.stem].get(j, -1)))
    lb_case = min(lbs); ub_old = min(fr["upper"] for fr in c["frames"] if fin(fr["upper"]))
    cls = "safe" if lb_case >= F_REQ else "not_certified"
    est = "est_fail" if (cls != "safe" and ub_old < F_REQ) else ""
    row = dict(design=c["design_index"], scenario=c["scenario_index"], beta=c["design"][0], L=c["design"][1], q=c["design"][2],
               lb=round(lb_case, 4), ub_uncertified=round(ub_old, 4), cls=cls, est=est, lb_improved=int(any(best[f.stem].values())))
    rows.append(row); by[row["design"]].append(row)
a.out.mkdir(parents=True, exist_ok=True)
with open(a.out / "cases_lbcert.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
out = []
for d in sorted(by):
    cs = by[d]; n = len(cs); ns = sum(r["cls"] == "safe" for r in cs); nn = n - ns; ne = sum(r["est"] == "est_fail" for r in cs)
    hi = cp(nn, n)[1]
    out.append(dict(design=d, beta=cs[0]["beta"], L=cs[0]["L"], q=cs[0]["q"], n=n, certified_safe=ns, not_certified=nn,
                    pf_upper=round(nn / n, 4), pf_upper_cp95=round(hi, 4), accepted=("yes" if hi <= a.target else "no"),
                    est_fail_uncertified=ne, est_pf_uncertified=round(ne / n, 4)))
with open(a.out / "designs_lbcert.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
for r in out: print(r)

"""Simplified Bishop against the certified lower bound.

Panels
------
a  Pair level: minimum Bishop factor of safety over the seven analysis
   times against the certified lower bound F- (lbcert 2026-12-12), for
   every evaluated pair; pairs without a finite lower bound (pit-floor
   heave) are drawn in a strip left of the axis break. Lines at
   F_req = 1.30; the quadrant where Bishop passes a pair that the lower
   bound does not certify is shaded.
b  Design level: two-sided 95 % Clopper-Pearson upper limit of the
   failure fraction from Bishop (Bishop F < 1.30) and from the
   certified classification (pairs not certified), for the 24 designs;
   p_max = 0.10.

Data: ``data_bishop_20261212/bishop_cases.csv`` (concatenated output of
job 110429, ``bishop_20261212/out/bishop_shard_<d>.csv`` on the cluster,
computation/RUNS.md) and ``data_lbcert_20261212/`` via
``lbcert_common.load``. Prints the counts used in the text.
Run: ``python fig_bishop.py``.
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import beta as beta_dist

from lbcert_common import F_REQ, P_MAX, load
from paths import FIGDATA
from nature_style import (FS, FULL_W, GREY, HERE, INK, MM, OI,
                          despine, export, letter)

HEAVE = "#762a83"


def cp_upper(k, n, level=.95):
    """Two-sided Clopper-Pearson upper limit."""
    a = (1 - level) / 2
    return np.where(k >= n, 1.0, beta_dist.ppf(1 - a, k + 1, n - k))


DES, CAS = load()
B = pd.read_csv(FIGDATA / "data_bishop_20261212" / "bishop_cases.csv")
M = CAS.merge(B[["design", "scenario", "bishop_min"]],
              on=["design", "scenario"], how="left", validate="1:1")
assert M.bishop_min.notna().all(), "missing Bishop rows"
M["cert"] = M.safe
M["b_safe"] = M.bishop_min >= F_REQ

# pair-level counts ----------------------------------------------------
tab = pd.crosstab(M.b_safe, M.cert)
print("pairs", len(M))
print("Bishop safe & certified", int((M.b_safe & M.cert).sum()))
print("Bishop safe & NOT certified", int((M.b_safe & ~M.cert).sum()),
      "(of which heave", int((M.b_safe & M.no_lb).sum()), ")")
print("Bishop unsafe & certified", int((~M.b_safe & M.cert).sum()))
print("Bishop unsafe & not certified",
      int((~M.b_safe & ~M.cert).sum()))
f = M[~M.no_lb]
diff = f.bishop_min - f.lb
print("Bishop - F-: median %.3f, IQR %.3f..%.3f, min %.3f, max %.3f,"
      " frac >0 %.3f" % (diff.median(), diff.quantile(.25),
                         diff.quantile(.75), diff.min(), diff.max(),
                         (diff > 0).mean()))
print("heave pairs Bishop min: %.3f..%.3f (n=%d)"
      % (M[M.no_lb].bishop_min.min(), M[M.no_lb].bishop_min.max(),
         int(M.no_lb.sum())))
for b_, g in M.groupby("beta"):
    print("beta", b_, "Bishop safe & not cert",
          int((g.b_safe & ~g.cert).sum()), "of", len(g))

# design-level ---------------------------------------------------------
g = M.groupby("design").agg(n=("scenario", "size"),
                            kb=("b_safe", lambda s: int((~s).sum())),
                            kc=("cert", lambda s: int((~s).sum())))
g["cp_b"] = cp_upper(g.kb.values, g.n.values)
g["cp_c"] = cp_upper(g.kc.values, g.n.values)
g = g.join(DES.set_index("design")[["beta", "L", "q", "cost",
                                    "accepted"]])
g["acc_b"] = g.cp_b <= P_MAX
g["acc_c"] = g.cp_c <= P_MAX
assert (g.acc_c == (g.accepted == "yes")).all()
print(g[["beta", "L", "q", "n", "kb", "cp_b", "kc", "cp_c", "acc_b",
         "acc_c", "cost"]].round(3).to_string())
lc = g[g.acc_b].sort_values("cost").head(1)
print("Bishop least-cost accepted:", lc.index.tolist(),
      lc.cost.round(1).tolist())
g.reset_index().to_csv(FIGDATA / "data_bishop_20261212"
                       / "bishop_designs.csv", index=False,
                       float_format="%.5f")

# figure ---------------------------------------------------------------
fig, (a, b) = plt.subplots(1, 2, figsize=(FULL_W, 62 * MM),
                           gridspec_kw=dict(wspace=.38,
                                            width_ratios=[1, 1.15]))
X0, X1, Y0, Y1 = 0.92, 1.85, 0.92, 1.8
XH = 0.96   # strip for pairs without a finite lower bound
a.fill_between([X0, F_REQ], F_REQ, Y1, color="#fbe3d6", lw=0,
               zorder=0)
a.axvline(F_REQ, color=INK, lw=.6, ls=(0, (3, 2)))
a.axhline(F_REQ, color=INK, lw=.6, ls=(0, (3, 2)))
a.plot([X0, X1], [X0, X1], color=GREY, lw=.6)
for b_, col, mk in ((25.0, OI["blue"], "o"), (30.0, OI["orange"], "s"),
                    (35.0, OI["vermilion"], "^")):
    s = f[f.beta == b_]
    a.scatter(s.lb, s.bishop_min, s=5, marker=mk, color=col, lw=0,
              label=f"{b_:.0f}°", zorder=2)
h = M[M.no_lb]
a.scatter(np.full(len(h), XH), h.bishop_min, s=16, marker="x",
          color=HEAVE, lw=.8, zorder=3, label="No $F^-$ (heave)")
a.set_xlim(X0, X1)
a.set_ylim(Y0, Y1)
a.set_xlabel(r"Certified lower bound $F^-$")
a.set_ylabel("Bishop factor of safety")
a.text(1.0, 1.77, "Bishop safe,\nnot certified", fontsize=FS,
       va="top", ha="left", color="#b2182b")
a.legend(loc="lower right", handletextpad=.2, borderaxespad=0,
         labelspacing=.2, markerscale=1.4, handlelength=1)
a.set_xticks([1.0, 1.25, 1.5, 1.75])

x = np.arange(len(g))
b.axhline(P_MAX, color=INK, lw=.6, ls=(0, (3, 2)))
b.scatter(x - .15, g.cp_c, s=12, marker="o", fc="white",
          ec=OI["blue"], lw=.9, label="Certified", zorder=3)
b.scatter(x + .15, g.cp_b, s=12, marker="D", color=OI["orange"],
          lw=0, label="Bishop", zorder=3)
for xi, row in zip(x, g.itertuples()):
    if row.acc_c:
        b.scatter(xi - .15, row.cp_c, s=12, color=OI["blue"], lw=0,
                  zorder=4)
b.set_xticks([0, 8, 16], ["d00", "d08", "d16"])
b.set_xticks(x, minor=True)
for xv in (7.5, 15.5):
    b.axvline(xv, color=GREY, lw=.5)
for xm, lab in ((3.5, "25°"), (11.5, "30°"), (19.5, "35°")):
    b.text(xm, 1.04, lab, ha="center", va="bottom", fontsize=FS)
b.set_ylim(0, 1.0)
b.set_xlim(-.7, 23.7)
b.set_xlabel("Design")
b.set_ylabel(r"Upper 95% limit of $p_{\mathrm{f}}$")
b.legend(loc="upper left", handletextpad=.2, borderaxespad=.1,
         bbox_to_anchor=(0, .72))
for ax, s in ((a, "a"), (b, "b")):
    despine(ax)
    letter(ax, s, x=-.3, y=1.0)
export(fig, "fig_bishop")
print("ok")

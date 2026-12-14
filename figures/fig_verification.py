"""Verification figure: pit Richards solver and limit-analysis bounds.

Panels
------
a  Spatial convergence of the v3 pit Richards solver
   (``RichardsPit.step`` of ``computation/v3/pit_hydraulics_v3.py``)
   for a steady manufactured solution on the unit square, with the
   retention parameters of the four horizons: nodal RMS pressure-head
   error against element size h (structured right triangles).
b  Temporal convergence on the 32 x 32 mesh: RMS difference between
   solutions with successive step sizes (Cauchy error) against dt.
c  Lower and upper bounds of the v3 limit analysis on the Griffiths
   and Lane (1999) 2:1 slope against face mesh size, with the
   published value 1.4 (printed to one decimal).
d  Change of the frame lower bound from the coarse mesh of the main
   study to the 1 m mesh and after the adaptive pass, for the 210
   refined frames with finite bounds (empirical distribution).

Data (``data_paper_stats/``): ``mms_pit_solver.csv`` and
``gl_mesh_study.csv`` (written locally by the scripts in
``computation/v3/verification_fe/``), ``frames_refined.csv`` (written
on the cluster by ``paper_stats.py``; see computation/RUNS.md).
Run: ``python fig_verification.py``.
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from nature_style import (FS, FULL_W, GREY, HERE, INK, MM, OI,
                          despine, export, letter)
from paths import FIGDATA

D = FIGDATA / "data_paper_stats"
mms = pd.read_csv(D / "mms_pit_solver.csv")
gl = pd.read_csv(D / "gl_mesh_study.csv").sort_values("h_m")
fr = pd.read_csv(D / "frames_refined.csv")
fr = fr[(fr.folder == "refined") & (fr.stage == "completed")]
fr = fr.dropna(subset=["coarse_lb", "lb_l0", "lb_final"])

HZ = {"Lateritic cover": (OI["orange"], "o"),
      "Upper saprolite": (OI["sky"], "s"),
      "Fissured saprolite": (OI["green"], "^"),
      "Bedrock": (OI["blue"], "D")}
LB, UB = OI["blue"], OI["vermilion"]


def order(x, y):
    return np.polyfit(np.log(x), np.log(y), 1)[0]


def orders(p):
    """Text for the range of fitted orders, rounded to 0.01."""
    lo, hi = round(min(p), 2), round(max(p), 2)
    return ("order %.2f" % lo if lo == hi
            else "order %.2f–%.2f" % (lo, hi))


def triangle(ax, x0, y0, k, f=2.0, label=None, below=True):
    """Slope triangle of order k starting at (x0, y0), width factor f."""
    x1, y1 = x0 * f, y0 * f ** k
    if below:
        ax.plot([x0, x1, x1, x0], [y0, y0, y1, y0], color=INK, lw=.6)
        ax.text(x1 * 1.08, np.sqrt(y0 * y1), str(k), ha="left",
                va="center", fontsize=FS)
    else:
        ax.plot([x0, x0, x1, x0], [y0, y1, y1, y0], color=INK, lw=.6)
        ax.text(x0 / 1.08, np.sqrt(y0 * y1), str(k), ha="right",
                va="center", fontsize=FS)


fig, axs = plt.subplots(2, 2, figsize=(FULL_W, 100 * MM),
                        gridspec_kw=dict(wspace=.4, hspace=.5,
                                         top=.92))
(a, b), (c, d) = axs

# a, b -- manufactured solution on the pit solver ---------------------
pa, pb = [], []
for name, (col, mk) in HZ.items():
    s = mms[(mms.material == name) & (mms.study == "space")]
    s = s.sort_values("h_m")
    a.loglog(s.h_m, s.rmse_m * 1e3, mk + "-", color=col, ms=3.5,
             lw=.9, mew=0, label=name)
    pa.append(order(s.h_m, s.rmse_m))
    t = mms[(mms.material == name) & (mms.study == "time")]
    t = t.dropna(subset=["cauchy_m"]).sort_values("steps")
    dt = 21600 / t.steps / 3600
    b.loglog(dt, t.cauchy_m * 1e3, mk + "-", color=col, ms=3.5,
             lw=.9, mew=0)
    pb.append(order(dt, t.cauchy_m))
triangle(a, .025, .03, 2, label="2")
a.set_xlabel("Element size $h$ (m)")
a.set_ylabel("Head error (mm)")
a.set_xticks([.016, .031, .063, .125],
             ["1/64", "1/32", "1/16", "1/8"])
a.xaxis.set_minor_formatter(plt.NullFormatter())
a.text(.03, .97, orders(pa), transform=a.transAxes, ha="left",
       va="top", fontsize=FS)
triangle(b, .06, .06, 1, label="1")
b.set_xlabel(r"Time step $\Delta t$ (h)")
b.set_ylabel("Step-to-step change (mm)")
b.set_xticks([.046875, .09375, .1875, .375],
             ["0.05", "0.09", "0.19", "0.38"])
b.xaxis.set_minor_formatter(plt.NullFormatter())
b.text(.03, .97, orders(pb), transform=b.transAxes, ha="left",
       va="top", fontsize=FS)
fig.legend(*a.get_legend_handles_labels(), loc="lower center",
           bbox_to_anchor=(.5, .945), ncol=4, markerscale=1.2,
           handlelength=1.6, handletextpad=.3, columnspacing=1.0)

# c -- Griffiths and Lane slope ---------------------------------------
c.fill_between(gl.h_m, gl.lb, gl.ub, color="#e5e5e5", lw=0)
c.plot(gl.h_m, gl.ub, "o-", color=UB, ms=3.5, lw=.9, mew=0,
       label="Upper bound")
c.plot(gl.h_m, gl.lb, "o-", color=LB, ms=3.5, lw=.9, mew=0,
       label="Lower bound")
c.axhline(1.4, color=INK, lw=.6, ls=(0, (3, 2)))
c.text(2.95, 1.401, "Published 1.4", ha="left", va="bottom",
       fontsize=FS)
c.set_xlabel("Face mesh size (m)")
c.set_ylabel("Factor of safety")
c.invert_xaxis()
c.legend(loc="upper right", handlelength=1.6, borderaxespad=.1)

# d -- coarse to fine lower bound, main study -------------------------
for v, col, lab_ in ((fr.lb_l0 - fr.coarse_lb, OI["sky"], "1 m"),
                     (fr.lb_final - fr.coarse_lb, LB,
                      "Adaptive")):
    v = np.sort(v.to_numpy())
    d.step(v, np.arange(1, len(v) + 1) / len(v), where="post",
           color=col, lw=1.1, label=lab_)
d.axvline(0, color=GREY, lw=.6, ls=(0, (2, 2)))
d.set_xlabel(r"Change of lower bound $\Delta F^-$")
d.set_ylabel("Fraction of frames")
d.set_ylim(0, 1.02)
d.legend(loc="lower right", handlelength=1.6, borderaxespad=.1)

for ax, s in zip(axs.ravel(), "abcd"):
    despine(ax)
    letter(ax, s, x=-.3, y=1.0)
export(fig, "fig_verification")
print("orders space", np.round(pa, 3), "time", np.round(pb, 3))
print(gl.to_string())

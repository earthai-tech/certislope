"""Hydraulic-response figure: the seasonal level controls the bounds.

Panels (all 25 deg designs of the main study, 128 scenarios)
------------------------------------------------------------
a  Water-table elevation below the crest before the storm against
   the seasonal level H_w, without devices (d00), with the well
   alone (d01) and with the 45 m drain and the well (d07).
b  Minimum lower bound over the seven analysis times against H_w for
   the same designs; scenarios without a finite lower bound (pit-
   floor heave) are omitted. Dashed: F_req = 1.30.
c  Paired gain of the minimum lower bound over d00 in the same
   scenario, for d01-d07 (box: quartiles; whiskers: 5-95 %).
d  Delivered fraction of the requested pumping rate during the event
   against H_w, for the four 25 deg designs with the well.

Data (``data_paper_stats/``): ``cases_stats.csv`` and
``water_table.csv`` (written on the cluster by ``paper_stats.py`` and
``water_table.py`` from the case files and stored nodal heads of the
main study; no new simulation), ``scenario_forcing_main.csv``.
Run: ``python fig_hydraulics.py``.
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from nature_style import (FULL_W, GREY, HERE, INK, MM, OI, despine,
                          export, letter)
from paths import FIGDATA

D = FIGDATA / "data_paper_stats"
c = pd.read_csv(D / "cases_stats.csv").merge(
    pd.read_csv(D / "water_table.csv"), on=["design", "scenario"])
c = c[c.beta == 25]
SHOW = {0: ("d00, no device", OI["vermilion"], "o"),
        1: ("d01, well", OI["sky"], "s"),
        7: ("d07, drain + well", OI["blue"], "^")}

fig, axs = plt.subplots(2, 2, figsize=(FULL_W, 105 * MM),
                        gridspec_kw=dict(wspace=.38, hspace=.45, top=.93))
(a, b), (cc, d) = axs

for k, (lab, col, mk) in SHOW.items():
    s = c[c.design == k]
    a.scatter(s.level, s.wt_crest0, s=5, marker=mk, color=col,
              lw=0, label=lab)
    f = s[s.nan_lb == 0]
    b.scatter(f.level, f.lb_min, s=4, marker=mk, color=col, lw=0,
              label=lab)
    for ax, y in ((a, s.wt_crest0), (b, f.lb_min)):
        x = s.level if ax is a else f.level
        p = np.polyfit(x, y, 1)
        xx = np.array([45, 55])
        ax.plot(xx, np.polyval(p, xx), color=col, lw=.6)
a.set_xlabel(r"Seasonal level $H_{\mathrm{w}}$ (m)")
a.set_ylabel("Water table $z$ (m)")
fig.legend(*a.get_legend_handles_labels(), loc="lower center",
           bbox_to_anchor=(.5, .945), ncol=3, markerscale=1.8,
           handletextpad=.2, columnspacing=1.2)
b.axhline(1.30, color=INK, lw=.5, ls=(0, (3, 2)))
b.text(55.2, 1.30, r"$F_{\mathrm{req}}$", ha="left", va="center",
       fontsize=8)
b.set_xlabel(r"Seasonal level $H_{\mathrm{w}}$ (m)")
b.set_ylabel(r"Minimum $F^-$")

p = c[c.nan_lb == 0].pivot_table(index="scenario", columns="design",
                                 values="lb_min")
gain = [(p[k] - p[0]).dropna().to_numpy() for k in range(1, 8)]
labels = ["d01", "d02", "d03", "d04", "d05", "d06", "d07"]
bp = cc.boxplot(gain, whis=(5, 95), widths=.55, showfliers=False,
                patch_artist=True, medianprops=dict(color=INK, lw=.7),
                boxprops=dict(lw=.5), whiskerprops=dict(lw=.5),
                capprops=dict(lw=.5))
for patch, k in zip(bp["boxes"], range(1, 8)):
    patch.set_facecolor(OI["sky"] if k % 2 else "white")
    patch.set_edgecolor(INK)
cc.set_xticks(range(1, 8), labels)
cc.set_ylabel(r"Gain in $F^-$ over d00")
cc.set_xlabel("Design (filled: with well)")
cc.set_ylim(-.01, .21)
cc.axhline(0, color=GREY, lw=.5, ls=(0, (2, 2)))

wells = {1: ("no drain", OI["vermilion"]), 3: ("15 m drain",
                                               OI["orange"]),
         5: ("30 m drain", OI["green"]), 7: ("45 m drain",
                                             OI["blue"])}
for k, (lab, col) in wells.items():
    s = c[c.design == k]
    d.scatter(s.level, s.pump_event, s=5, color=col, lw=0, label=lab)
d.set_xlabel(r"Seasonal level $H_{\mathrm{w}}$ (m)")
d.set_ylabel("Delivered fraction")
d.set_ylim(0, 1.02)
d.legend(loc="upper left", ncol=1, markerscale=1.8,
         handletextpad=.2, labelspacing=.25, borderaxespad=.1)

for ax, s in zip(axs.ravel(), "abcd"):
    despine(ax)
    letter(ax, s, x=-.3, y=1.0)
export(fig, "fig_hydraulics")
print("ok")

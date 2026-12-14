"""Figure 3 of the v3 paper: pit-floor heave is set by the uplift
gradient below the floor, not by an extreme level or storm.

Panels
------
a  Peak pit-floor uplift ratio -(du/dz)/gamma of design d03 (largest
   element value in the window x -20..40 m, z -15..15 m over the
   seven analysis times) against the seasonal level H_w, one dot per
   scenario of the main population, coloured by storm depth P.
   Open triangles: the four scenarios with no finite lower bound in
   every 25 deg design (pit-floor heave).
b  Uplift ratio per element near the toe for d03, scenario 33
   (heave), at the analysis time of its window peak.
c  The same for d03, scenario 85 (certified safe, H_w within 0.07 m
   of scenario 33).

Data
----
``data_lbcert_20261212/cases_lbcert.csv`` (lower-bound certification
of 12 December 2026, see ``lbcert_common``);
``fig_design_results_src/scenario_forcing_main.csv`` (forcing of the
main population, KL seed 662607, level seed 577215);
``data_heave_maps/peak_uplift_d03.csv`` and
``data_heave_maps/uplift_d03_s0XX.npz``, written on the cluster by
``peak_uplift_d03.py`` and ``extract_uplift.py`` from the stored
nodal heads of the main study (post-processing, no new simulation).
Writes ``data_heave_maps/fig03_panel_a.csv`` (scenario, H_w, P, peak
ratio, frame, heave flag).

Style follows ``fig02_lbcert_designs.py`` (Arial, editable text).
Full text width (119 mm). Outputs PDF, SVG, EPS and PNG at 600 dpi.
Run: ``python fig03_heave_scenarios.py``.
"""
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import numpy as np
import pandas as pd
from matplotlib.collections import PolyCollection

from lbcert_common import HERE, load
from paths import FIGDATA

MM = 1 / 25.4
mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "mathtext.fontset": "custom", "mathtext.rm": "Arial",
    "mathtext.it": "Arial:italic", "mathtext.bf": "Arial:bold",
    "font.size": 8, "axes.labelsize": 8,
    "xtick.labelsize": 8, "ytick.labelsize": 8,
    "legend.fontsize": 8, "axes.linewidth": .5,
    "xtick.major.width": .5, "ytick.major.width": .5,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "xtick.major.pad": 1.5, "ytick.major.pad": 1.5,
    "axes.labelpad": 2, "svg.fonttype": "none",
    "pdf.fonttype": 42, "ps.fonttype": 42,
})
INK = "#222222"; HEAVE = "#762a83"; HOT = "#d7301f"  # as Fig. 2
WIN = dict(x=(-20.0, 40.0), z=(-15.0, 15.0))         # map window (m)
VMIN, VMAX = 0.0, 1.2
BETA = 25.0                                            # d03 angle (deg)
DATA = FIGDATA / "data_heave_maps"


def letter(ax, s, x=-.16, y=1.0):
    ax.text(x, y, s, transform=ax.transAxes, fontsize=9.5,
            fontweight="bold", va="bottom", ha="left")


def despine(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def window_peak(z):
    """Frame index and value of the largest ratio inside WIN."""
    c = z["nodes"][z["tri"]].mean(1)
    m = ((c[:, 0] > WIN["x"][0]) & (c[:, 0] < WIN["x"][1])
         & (c[:, 1] > WIN["z"][0]) & (c[:, 1] < WIN["z"][1]))
    pk = z["ratio"][:, m].max(1)
    k = int(pk.argmax())
    return k, float(pk[k])


def uplift_map(ax, tag, title):
    z = np.load(DATA / f"uplift_{tag}.npz")
    k, peak = window_peak(z)
    nodes, tri, r = z["nodes"], z["tri"], z["ratio"][k]
    tr = mtri.Triangulation(nodes[:, 0], nodes[:, 1], tri)
    pc = ax.tripcolor(tr, facecolors=r, cmap="cividis", vmin=VMIN,
                      vmax=VMAX, edgecolors="face", lw=.05,
                      rasterized=True)
    hot = r > 1.0
    if hot.any():
        ax.add_collection(PolyCollection(nodes[tri[hot]], fc="none",
                                         ec=HOT, lw=.7, zorder=4))
    xs = np.array([WIN["x"][0], 0.0,
                   WIN["z"][1] / np.tan(np.deg2rad(BETA))])
    ax.plot(xs, np.maximum(xs, 0) * np.tan(np.deg2rad(BETA)),
            color=INK, lw=.7, zorder=5)
    ax.set_xlim(*WIN["x"]); ax.set_ylim(*WIN["z"])
    ax.set_aspect("equal")
    ax.set_xticks([-20, 0, 20, 40]); ax.set_yticks([-10, 0, 10])
    despine(ax)
    t_h = z["times_s"][k] / 3600
    ax.text(.02, .97, title, transform=ax.transAxes, ha="left",
            va="top", fontsize=8)
    ax.text(.98, .05, f"max {peak:.2f}",
            transform=ax.transAxes, ha="right", va="bottom",
            fontsize=8, color="white")
    return pc, k, peak


# ---- data ------------------------------------------------------------
_, cas = load()
frc = pd.read_csv(FIGDATA / "fig_design_results_src"
                  / "scenario_forcing_main.csv")
pk = pd.read_csv(DATA / "peak_uplift_d03.csv")
c25 = cas[cas.beta == 25.0]
heave = sorted(set.intersection(*[
    set(g[g.no_lb].scenario) for _, g in c25.groupby("design")]))
d03 = cas[cas.design == 3][["scenario", "safe", "no_lb"]]
A = frc.merge(pk, on="scenario").merge(d03, on="scenario")
A["heave"] = A.scenario.isin(heave)
assert len(A) == 128 and A.heave.sum() == 4
assert not (~A.safe & ~A.no_lb).any()      # no other uncertified d03
A[["scenario", "level_m", "P_mm", "peak_ratio", "frame", "heave"]].to_csv(
    DATA / "fig03_panel_a.csv", index=False, float_format="%.4f")
sep = (A[A.heave].peak_ratio.min(), A[~A.heave].peak_ratio.max())

# ---- layout ----------------------------------------------------------
fig = plt.figure(figsize=(102 * MM, 90 * MM))
gs = fig.add_gridspec(2, 3, width_ratios=[1, 1, .05],
                      height_ratios=[1, 1.05], wspace=.12, hspace=.3,
                      left=0, right=1, top=1, bottom=0)

# a: peak uplift ratio against H_w, coloured by storm depth -----------
ax = fig.add_subplot(gs[0, :2])
n = A[~A.heave]
sc = ax.scatter(n.level_m, n.peak_ratio, c=n.P_mm, cmap="cividis",
                vmin=40, vmax=160, s=12, lw=0, zorder=2)
h = A[A.heave]
ax.scatter(h.level_m, h.peak_ratio, marker="^", s=34, fc="none",
           ec=HEAVE, lw=1.0, zorder=3)
ax.axhline(1.0, color=INK, lw=.6, ls="--", zorder=1)
ax.text(49.2, 1.01, "uplift = unit weight", ha="center", va="bottom",
        fontsize=8)
ax.text(52.0, 1.117, "Floor heave (4)", ha="left", va="center",
        fontsize=8, color=HEAVE)
for s_, lab, off in ((33, "b", (-16, 8)), (85, "c", (-14, -14))):
    r = A[A.scenario == s_].iloc[0]
    ax.annotate(lab, (r.level_m, r.peak_ratio), xytext=off,
                textcoords="offset points", fontsize=8,
                fontweight="bold", ha="center", va="center",
                arrowprops=dict(arrowstyle="-", lw=.5, color=INK,
                                shrinkA=1.5, shrinkB=2.5))
ax.set_xlim(44.7, 55.3); ax.set_ylim(.5, 1.27)
ax.set_xlabel("Seasonal level $H_{\\rm w}$ (m)")
ax.set_ylabel("Peak uplift ratio")
despine(ax)
letter(ax, "a", x=-.11)
cax = ax.inset_axes([.03, .86, .3, .04])
cb = fig.colorbar(sc, cax=cax, orientation="horizontal")
cb.set_ticks([40, 100, 160])
cb.ax.tick_params(labelsize=8, width=.4, length=1.5, pad=1)
cb.outline.set_linewidth(.4)
cb.ax.set_title("Storm depth $P$ (mm)", fontsize=8, pad=2)

# b, c: uplift maps with one shared colour bar ------------------------
axb = fig.add_subplot(gs[1, 0])
pc, kb, pb = uplift_map(axb, "d03_s033", "Scenario 33")
axb.set_ylabel("$z$ (m)")
axb.set_xlabel("$x$ (m)")
letter(axb, "b", x=-.22)
axc = fig.add_subplot(gs[1, 1], sharex=axb, sharey=axb)
_, kc, pc_ = uplift_map(axc, "d03_s085", "Scenario 85")
axc.set_xlabel("$x$ (m)")
axc.tick_params(labelleft=False)
letter(axc, "c", x=-.08)
cbax = fig.add_subplot(gs[1, 2])
cb2 = fig.colorbar(pc, cax=cbax, extend="both")
cb2.set_ticks([0, .4, .8, 1.0, 1.2])
cb2.ax.axhline(1.0, color=HOT, lw=.9)
cb2.set_label("Uplift ratio", fontsize=8, labelpad=2)
cb2.ax.tick_params(labelsize=8, width=.4, length=2, pad=1)
cb2.outline.set_linewidth(.4)


def fit_cbar(event=None):
    """Match the colour bar to the drawn height of maps b and c."""
    b, c = axb.get_position(), axc.get_position()
    p = cbax.get_position()
    cbax.set_position([c.x1 + .015, c.y0, p.width * .6, c.y1 - c.y0])


fig.canvas.draw()
fit_cbar()
for ext in ("pdf", "svg", "eps", "png"):
    fig.savefig(HERE / f"fig03_heave_scenarios.{ext}", dpi=600,
                bbox_inches="tight", pad_inches=.02)
print("separation: heave min", round(sep[0], 3), "other max",
      round(sep[1], 3), "| median", round(A.peak_ratio.median(), 3),
      "| b", kb, round(pb, 3), "| c", kc, round(pc_, 3))

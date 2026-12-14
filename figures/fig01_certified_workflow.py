"""Figure 1 of the v3 paper: certified design workflow (Nature style).

Panels
------
a  Design space on the pit section (24 designs).
b  Groundwater state of one computed case (30 deg, pump on,
   H_w = 55 m, end of storm), data in ``fig01_data_panel_b.npz``.
c  Lower-bound certification of the 128 scenarios of d00.
d  Failure-probability upper bound of the 24 designs against cost.
Data for c and d: ``data_lbcert_20261212`` (see ``lbcert_common``).

Style: Arial 6.5 pt (5-5.5 pt for ticks and annotations), bold
lowercase panel letters, drawn at the journal text width
(svjour3 smallextended: 338 pt = 119 mm) so that it is printed
at 100 %, tight bounding box.
Outputs: PDF, SVG (editable text), EPS and PNG (600 dpi).
Run from this folder: ``python fig01_certified_workflow.py``.
"""
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Circle
from matplotlib.tri import Triangulation

from lbcert_common import F_REQ, P_MAX, load

MM = 1 / 25.4
mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "mathtext.fontset": "custom", "mathtext.rm": "Arial",
    "mathtext.it": "Arial:italic", "mathtext.bf": "Arial:bold",
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8,
    "xtick.labelsize": 8, "ytick.labelsize": 8,
    "legend.fontsize": 8, "axes.linewidth": .5,
    "xtick.major.width": .5, "ytick.major.width": .5,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "xtick.major.pad": 1.5, "ytick.major.pad": 1.5,
    "axes.labelpad": 2, "lines.linewidth": .8,
    "svg.fonttype": "none", "pdf.fonttype": 42, "ps.fonttype": 42,
})
INK = "#222222"; SAFE = "#1b7837"; FAIL = "#b2182b"
UND = "#e08214"; GREY = "#9a9a9a"; BLUE = "#2166ac"
HZ = [(55, 60, "#e9d8b8", "Laterite"),
      (40, 55, "#f1e6cf", "Upper saprolite"),
      (20, 40, "#dfe9d6", "Fissured\nsaprolite"),
      (-60, 20, "#dcdcdc", "Bedrock")]
XL, ZL = (-20, 160), (-5, 68)


def surface(x, beta):
    return np.clip(x * np.tan(np.deg2rad(beta)), 0, 60)


def label(ax, letter, title):
    """Bold lowercase panel letter and a short plain title."""
    ax.text(0, 1.02, letter, transform=ax.transAxes, fontsize=9.5,
            fontweight="bold", va="bottom", ha="left")
    ax.annotate(title, (0, 1.02), xycoords="axes fraction",
                xytext=(10, 0), textcoords="offset points",
                fontsize=8, va="bottom", ha="left")


def despine(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


# Top panels have equal aspect (71 m x 180 m); the figure size is
# chosen so they fill their cells and no blank band appears.
fig = plt.figure(figsize=(108 * MM, 152 * MM))
gs = fig.add_gridspec(3, 2, height_ratios=[1, 1, 1.3], hspace=.32,
                      wspace=.34, left=0, right=.93, top=1,
                      bottom=0)

# a: design space -----------------------------------------------------
ax = fig.add_subplot(gs[0, :])
xs = np.linspace(*XL, 600)
top = surface(xs, 25)
for lo, hi, col, _ in HZ:
    ax.fill_between(xs, max(lo, ZL[0]), np.minimum(hi, top),
                    where=top > lo, color=col, lw=0)
for b, ls in ((25, "-"), (30, "--"), (35, ":")):
    ax.plot(xs, surface(xs, b), color=INK, lw=.9, ls=ls)
    xc = 60 / np.tan(np.deg2rad(b))
    ax.text(xc, 60.8, f"{b}°", ha="right", va="bottom",
            fontsize=8)
for z in (20, 40, 55):
    ax.plot(xs, np.where(top > z, z, np.nan), color="#8c7a5b",
            lw=.35, ls=(0, (3, 2)))
x0 = 24 / np.tan(np.deg2rad(30))
v = np.array([np.cos(np.deg2rad(5)), np.sin(np.deg2rad(5))])
for L, a in ((45, .35), (30, .6), (15, 1.)):
    p = np.array([x0, 24]) + L * v
    # pre-blended tints: EPS has no transparency
    tint = mpl.colors.to_rgb(BLUE)
    tint = tuple(a * c + (1 - a) * 1 for c in tint)
    ax.plot([x0, p[0]], [24, p[1]], color=tint, lw=1.8,
            solid_capstyle="butt")
ax.text(48, 13, "drain, $L$ = 15, 30, 45 m", color=BLUE, fontsize=8)
ax.add_patch(Circle((110, 28), 2, color=BLUE))
ax.plot([110, 110], [30, 60], color=BLUE, lw=.7)
ax.annotate("well,\n$q$ = 0 or\n"
            r"$5\times10^{-6}\,\mathrm{m^2\,s^{-1}}$",
            xy=(108.5, 29.5), xytext=(-18, 62), color=BLUE,
            va="top", linespacing=1.1,
            fontsize=8, arrowprops=dict(arrowstyle="-", color=BLUE,
                                        lw=.45))
for lo, hi, _, name in HZ[:3]:
    zt = {55: 64, 40: 47.5, 20: 31}[lo]
    ax.text(158, zt, name, ha="right", va="center", fontsize=8,
            linespacing=1.05,
            color="#5a4a30")
ax.text(158, 8, "Bedrock", ha="right", va="center", fontsize=8,
        color="#555555")
ax.set_xlim(*XL); ax.set_ylim(*ZL); ax.set_aspect("equal")
ax.set_xlabel("$x$ (m)"); ax.set_ylabel("$z$ (m)")
label(ax, "a", "Designs: angle × drain × pump (24)")

# b: groundwater state ------------------------------------------------
ax = fig.add_subplot(gs[1, :])
d = np.load("fig01_data_panel_b.npz")
nodes, tri, heads = d["nodes"], d["tri"], d["heads"]
psi = heads[3] - nodes[:, 1]  # analysis time 4 = end of storm
T = Triangulation(nodes[:, 0], nodes[:, 1], tri)
cm = mpl.colors.LinearSegmentedColormap.from_list(
    "psi", ["#8c510a", "#dfc27d", "#f5f5f5", "#92c5de", "#2166ac"])
norm = mpl.colors.TwoSlopeNorm(vmin=-30, vcenter=0, vmax=30)
tp = ax.tripcolor(T, np.clip(psi, -30, 30), cmap=cm, norm=norm,
                  shading="gouraud", rasterized=True)
ax.tricontour(T, psi, levels=[0], colors=[BLUE], linewidths=1.0)
ax.add_patch(Circle((110, 28), 2, fill=False, ec=INK, lw=.6))
ax.annotate("water table ($\\psi$ = 0)", xy=(86, 29.2),
            xytext=(66, 46), fontsize=8, color=BLUE, ha="center",
            arrowprops=dict(arrowstyle="-", color=BLUE, lw=.45))
ax.annotate("", xy=(156, 55), xytext=(156, 45),
            arrowprops=dict(arrowstyle="<->", color=INK, lw=.5,
                            mutation_scale=5, shrinkA=0,
                            shrinkB=0))
ax.text(152, 50, "$H_{\\rm w}$ ~\nU(45, 55) m", ha="right",
        va="center", fontsize=8, linespacing=1.1)
ax.set_xlim(*XL); ax.set_ylim(*ZL); ax.set_aspect("equal")
ax.set_xlabel("$x$ (m)"); ax.tick_params(labelleft=False)
label(ax, "b", "Scenario: random fields, seasonal level, storm")
cax = ax.inset_axes([1.015, .08, .022, .84])
cb = fig.colorbar(tp, cax=cax)
cb.set_label("$\\psi$ (m)", fontsize=8, labelpad=1)
cb.ax.tick_params(labelsize=8, width=.4, length=2, pad=1)
cb.set_ticks([-30, -15, 0, 15, 30]); cb.outline.set_linewidth(.4)
ins = ax.inset_axes([.02, .62, .24, .34])
D = 23.5; al = .5; t = np.linspace(0, D + 48, 400); P = 100
r = np.where(t <= al * D, 2 * P * t / (al * D * D),
             np.where(t <= D, 2 * P * (D - t) / ((1 - al) * D * D),
                      0))
ins.fill_between(t, r, color="#8fb2d6", lw=0)
ins.set_xlim(0, D + 48); ins.set_ylim(0, r.max() * 1.5)
tt = [0, al * D, D / 2, D, D + 6, D + 24, D + 48]
ins.plot(np.clip(tt, 1.5, D + 46.5), [r.max() * 1.3] * 7, "v",
         ms=2.2, color=INK)
ins.set_xticks([]); ins.set_yticks([]); ins.patch.set_facecolor("white")
ins.text(.97, .45, "storm,\n7 times", transform=ins.transAxes,
         ha="right", va="center", fontsize=8)
for s in ins.spines.values():
    s.set_linewidth(.4)

# c: one-sided certification of one design (lbcert_20261212) ----------
DES, CASES = load()
DC = 0  # d00: 25 deg, no drain, no pump
cc = CASES[CASES.design == DC].sort_values("lb").reset_index(drop=True)
ax = fig.add_subplot(gs[2, 0])
ok = cc[~cc.no_lb]
YBOT = 1.04  # row for cases without a lower bound
ax.vlines(ok.index, ok.lb, ok.ub_uncertified, color="#d9d9d9", lw=.5,
          zorder=1)
ax.scatter(ok.index, ok.ub_uncertified, s=2.5, marker="_",
           color=GREY, lw=.5, zorder=2)
col = np.where(ok.safe, SAFE, UND)
ax.scatter(ok.index, ok.lb, s=4, color=col, lw=0, zorder=3)
nl = cc[cc.no_lb]
ax.scatter(nl.index, [YBOT] * len(nl), s=9, marker="x", color=FAIL,
           lw=.6, zorder=3, clip_on=False)
ax.axhline(F_REQ, color=INK, lw=.7, ls="--")
ax.text(len(cc), F_REQ - .008, "$F_{\\rm req}$ = 1.30", ha="right",
        va="top", fontsize=8)
ax.set_xlim(-2, len(cc) + 1); ax.set_ylim(1.02, 1.66)
ax.set_xlabel("Scenario rank by lower bound")
ax.set_ylabel("Factor of safety")
h = [Line2D([], [], ls="", marker="o", ms=2.5, color=SAFE),
     Line2D([], [], ls="", marker="o", ms=2.5, color=UND),
     Line2D([], [], ls="", marker="x", ms=3, mew=.6, color=FAIL),
     Line2D([], [], ls="", marker="_", ms=4, mew=.6, color=GREY)]
n_s = int(cc.safe.sum()); n_u = int((~cc.safe & ~cc.no_lb).sum())
ax.legend(h, [f"Certified safe ({n_s})",
              f"Not certified ({n_u})",
              f"Floor heave ({len(nl)})",
              "Upper bound"],
          loc="lower right", frameon=False, handlelength=1,
          borderaxespad=.2, labelspacing=.3)
label(ax, "c", "Certification of d00")
despine(ax)

# d: interval risk and decision (lbcert_20261212) ---------------------
ax = fig.add_subplot(gs[2, 1])
MK = {25.0: "o", 30.0: "s", 35.0: "^"}
for _, r in DES.iterrows():
    c = SAFE if r.accepted == "yes" else UND
    x = r.cost / 1e3
    ax.vlines(x, 0, r.pf_upper_cp95, color=c, lw=.9, zorder=2)
    ax.scatter(x, r.pf_upper, s=10, marker=MK[r.beta], fc="white",
               ec=c, lw=.6, zorder=3)
ax.axhline(P_MAX, color=INK, lw=.7, ls="--")
ax.text(11.9, P_MAX + .012, "$p_{\\max}$ = 0.10", ha="right",
        va="bottom", fontsize=8)
acc = DES[DES.accepted == "yes"].sort_values("cost").iloc[0]
ax.annotate(f"Least-cost certified\n(d{int(acc.design):02d})",
            xy=(acc.cost / 1e3, acc.pf_upper_cp95 + .02),
            xytext=(10.2, .5), ha="center",
            fontsize=8, color=SAFE,
            arrowprops=dict(arrowstyle="-|>", color=SAFE, lw=.5,
                            mutation_scale=5, shrinkA=1, shrinkB=0))
h = [Line2D([], [], ls="", marker=MK[b], ms=3, mfc="white",
            mec=INK, mew=.6) for b in (25.0, 30.0, 35.0)]
h += [Line2D([], [], color=SAFE, lw=.9),
      Line2D([], [], color=UND, lw=.9)]
ax.legend(h, ["25°", "30°", "35°", "Accepted", "Rejected"],
          loc="upper right", frameon=False, handlelength=1,
          borderaxespad=.1, labelspacing=.25, ncol=2,
          columnspacing=.8, handletextpad=.4)
ax.set_xlim(-.4, 12); ax.set_ylim(0, 1.42)
ax.set_yticks([0, .2, .4, .6, .8, 1.0])
ax.set_xlabel("Cost (10$^3$ USD m$^{-1}$)")
ax.set_ylabel("Upper limit of $p_{\\rm f}$")
label(ax, "d", "Risk and decision")
despine(ax)

for ext in ("pdf", "svg", "eps", "png"):
    fig.savefig(f"fig01_certified_workflow.{ext}", dpi=600,
                bbox_inches="tight", pad_inches=.02)
print("ok")

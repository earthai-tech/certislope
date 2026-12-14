"""Figure 2 of the v3 paper: lower-bound certification of the 24 designs.

Panels
------
a  Upper 95 % Clopper-Pearson limit of the failure probability per
   design (angle x drain x pump), with the count of not-certified
   scenarios k over the n scenarios evaluated.
b  Fraction of not-certified scenarios per design, split by cause:
   no finite lower bound (pit-floor heave); lower bound < F_req with
   an uncertified upper bound < F_req (indicative failure); lower
   bound < F_req with uncertified upper bound >= F_req (undecided).

Data: ``data_lbcert_20261212`` (see ``lbcert_common``). Nature-style
layout at the journal text width (119 mm). Outputs PDF, SVG (editable
text), EPS, PNG 600 dpi. Designs are labelled d00-d23 as in the text. Run: ``python fig02_lbcert_designs.py``.
"""
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch, Rectangle

from lbcert_common import F_REQ, P_MAX, load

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
INK = "#222222"; SAFE = "#1b7837"; FAIL = "#b2182b"
UND = "#e08214"; HEAVE = "#762a83"
BETAS = (25.0, 30.0, 35.0); LS = (0.0, 15.0, 30.0, 45.0)


def label(ax, letter, title, y=1.03):
    ax.text(0, y, letter, transform=ax.transAxes, fontsize=9.5,
            fontweight="bold", va="bottom", ha="left")
    ax.text(.035, y, title, transform=ax.transAxes, fontsize=8,
            va="bottom", ha="left")


des, cas = load()
fig = plt.figure(figsize=(95 * MM, 90 * MM))
gs = fig.add_gridspec(2, 1, height_ratios=[1, 1.25], hspace=.5,
                      left=0, right=1, top=1, bottom=0)

# a: CP95 upper limit per design ---------------------------------------
ax = fig.add_subplot(gs[0])
cmap = mpl.colormaps["YlOrBr"]
norm = mpl.colors.Normalize(0, 1)
for i, b in enumerate(BETAS):
    for j, (L, pump) in enumerate([(L, p) for L in LS
                                   for p in (False, True)]):
        r = des[(des.beta == b) & (des.L == L) & (des.pump == pump)]
        r = r.iloc[0]
        v = r.pf_upper_cp95
        ax.add_patch(Rectangle((j, i), 1, 1, fc=cmap(norm(v)),
                               ec="white", lw=.8))
        if r.accepted == "yes":
            ax.add_patch(Rectangle((j + .06, i + .08), .88, .84,
                                   fill=False, ec=SAFE, lw=1.1))
        tc = "white" if v > .6 else INK
        txt = f"{v:.3f}" if v < .2 else f"{v:.2f}"
        ax.text(j + .5, i + .36, txt, ha="center",
                va="center", fontsize=8, color=tc,
                fontweight="bold" if r.accepted == "yes" else None)
        ax.text(j + .5, i + .74, f"{int(r.not_certified)}/{int(r.n)}",
                ha="center", va="center", fontsize=8, color=tc)
ax.set_xlim(0, 8); ax.set_ylim(3, 0)
ax.set_yticks([.5, 1.5, 2.5])
ax.set_yticklabels([f"{b:.0f}°" for b in BETAS])
ax.set_ylabel("Angle $\\beta$")
ax.set_xticks(np.arange(8) + .5)
ax.set_xticklabels(["off", "on"] * 4)
ax.tick_params(length=0)
for k, L in enumerate(LS):
    ax.text(2 * k + 1, 3.36, f"$L$ = {L:.0f} m", ha="center",
            va="top", fontsize=8)
    ax.plot([2 * k + .1, 2 * k + 1.9], [3.33, 3.33], color=INK,
            lw=.4, clip_on=False)
ax.text(-.08, 3.06, "Pump", ha="right", va="top", fontsize=8)
for s in ax.spines.values():
    s.set_visible(False)
cax = ax.inset_axes([1.015, 0, .018, 1])
cb = fig.colorbar(mpl.cm.ScalarMappable(norm, cmap), cax=cax)
cb.set_label("Upper 95 % limit of $p_{\\rm f}$", fontsize=8,
             labelpad=1.5)
cb.ax.tick_params(labelsize=8, width=.4, length=2, pad=1)
cb.outline.set_linewidth(.4)
label(ax, "a", "Upper limit of the failure probability "
      f"(frame: accepted, ≤ {P_MAX:.2f})")

# b: causes of non-certification --------------------------------------
ax = fig.add_subplot(gs[1])
order = des.sort_values(["beta", "L", "pump"]).design.to_numpy()
heave, indic, undec = [], [], []
for d_ in order:
    c = cas[cas.design == d_]; n = len(c)
    nc = c[~c.safe]
    heave.append(nc.no_lb.sum() / n)
    lbbad = nc[~nc.no_lb]
    indic.append((lbbad.ub_uncertified < F_REQ).sum() / n)
    undec.append((lbbad.ub_uncertified >= F_REQ).sum() / n)
x = np.arange(len(order))
heave, indic, undec = map(np.asarray, (heave, indic, undec))
ax.bar(x, heave, .72, color=HEAVE, lw=0)
ax.bar(x, undec, .72, bottom=heave, color=UND, lw=0)
ax.bar(x, indic, .72, bottom=heave + undec, color=FAIL, lw=0)
ax.axhline(P_MAX, color=INK, lw=.6, ls="--")
ax.text(7.4, P_MAX + .02, "$p_{\\max}$ = 0.10", ha="right",
        va="bottom", fontsize=8)
for k in (8, 16):
    ax.axvline(k - .5, color="#bbbbbb", lw=.4)
for k, b in enumerate(BETAS):
    ax.text(8 * k + 3.5, 1.015, f"$\\beta$ = {b:.0f}°", ha="center",
            va="bottom", fontsize=8)
nn = des.set_index("design").loc[order, "n"].to_numpy()
ax.set_xticks(x)
ax.set_xticklabels([f"d{int(d_):02d}" for d_ in order], rotation=90,
                   fontsize=8)
ax.tick_params(axis="x", length=1.5, pad=1)
ax.set_xlim(-.6, 23.6); ax.set_ylim(0, 1.0)
ax.set_xlabel("Design")
ax.set_ylabel("Fraction of scenarios\nnot certified")
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.legend([Patch(color=HEAVE), Patch(color=UND), Patch(color=FAIL)],
          ["No finite LB (heave)",
           "LB < 1.30, UB ≥ 1.30",
           "LB < 1.30, UB < 1.30"],
          loc="upper left", frameon=False, handlelength=1,
          handleheight=.8, handletextpad=.4, borderaxespad=.2,
          labelspacing=.3,
          bbox_to_anchor=(0, .93))
label(ax, "b", "Causes of non-certification", y=1.1)

for ext in ("pdf", "svg", "eps", "png"):
    fig.savefig(f"fig02_lbcert_designs.{ext}", dpi=600,
                bbox_inches="tight", pad_inches=.02)
print("ok")

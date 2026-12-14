"""Pair-level refinement and cost statistics (local, read-only)."""
import numpy as np
import pandas as pd
import os
import sys
from pathlib import Path

# Read the tables from <DATA_DIR>/figures/data_paper_stats (see README).
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import FIGDATA  # noqa: E402

os.chdir(FIGDATA / "data_paper_stats")

c = pd.read_csv("cases_stats.csv")
lb = pd.read_csv("../data_lbcert_20261212/cases_lbcert.csv")
c = c.merge(lb[["design", "scenario", "lb", "cls", "lb_improved"]],
            on=["design", "scenario"])
r = pd.read_csv("runs_refined.csv")
f = pd.read_csv("frames_refined.csv")
c["case"] = [f"v3_d{d:02d}_s{s:03d}" for d, s in
             zip(c.design, c.scenario)]
ref = r[r.folder == "refined"]
c["refine_run"] = c.case.isin(ref.case)
c["refine_done"] = c.case.isin(ref[ref.stage == "completed"].case)
coarse_cert = c.lb_min >= 1.30
print("pairs", len(c), "coarse certified", int(coarse_cert.sum()),
      "final certified", int((c.cls == "safe").sum()))
print("refinement runs started", int(c.refine_run.sum()),
      "completed", int(c.refine_done.sum()))
print("certified only after refinement",
      int(((~coarse_cert) & (c.cls == "safe")).sum()))
x = c[c.refine_done]
print("refined pairs certified", int((x.cls == "safe").sum()), "of",
      len(x))
print(" by design:", x.groupby("design").cls.apply(
    lambda s: f"{(s == 'safe').sum()}/{len(s)}").to_dict())
# frames
g = f[(f.folder == "refined") & (f.stage == "completed")]
print("refined frames", len(g), "raised above 1.30",
      int(((g.coarse_lb < 1.3) & (g.lb_final >= 1.3)).sum()))
print("frames per run", ref[ref.stage == "completed"]
      .n_frames_refined.describe().round(2).to_dict())
# costs (core-hours, one core per task)
main_h = c.elapsed_h.sum()
ref_h = ref.elapsed_h.sum()
print("main completed core-h %.0f, refinement core-h %.0f "
      "(completed %.0f, unfinished %.0f)" % (
          main_h, ref_h,
          ref[ref.stage == "completed"].elapsed_h.sum(),
          ref[ref.stage != "completed"].elapsed_h.sum()))
# exhaustive fine evaluation of the same 1811 pairs: 7 frames on
# the 1 m mesh with one adaptive pass, per-frame time = median of
# measured refined frames; hydraulics as measured.
hyd = (c.elapsed_h - c.lb_h - c.ub_h).sum()
fr_med = g.frame_s.median() / 3600
fr_mean = g.frame_s.mean() / 3600
l0_med = (g.lb_s_l0 + g.ub_s_l0).median() / 3600
for name, v in (("median", fr_med), ("mean", fr_mean),
                ("level-0 only median", l0_med)):
    ex = hyd + 7 * len(c) * v
    print("exhaustive (%s frame %.2f h): %.0f core-h; ratio %.1f"
          % (name, v, ex, ex / (main_h + ref_h)))
full = 24 * 128
print("full grid pairs", full, "evaluated", len(c),
      "saved %.0f%%" % (100 * (1 - len(c) / full)))
lbonly = c.lb_h.sum() + hyd + g.lb_s_l0.sum() / 3600 \
    + g.lb_s_l1.fillna(0).sum() / 3600
print("LB-only share of main: LB %.0f h, UB %.0f h, hyd %.0f h"
      % (c.lb_h.sum(), c.ub_h.sum(), hyd))
print("refined frames: LB l0 %.0f h UB l0 %.0f h LB l1 %.0f h UB l1"
      " %.0f h" % (g.lb_s_l0.sum() / 3600, g.ub_s_l0.sum() / 3600,
                   g.lb_s_l1.sum() / 3600, g.ub_s_l1.sum() / 3600))
print("per-frame medians s: coarse LB %.0f UB %.0f | fine l0 LB %.0f"
      " UB %.0f | l1 LB %.0f UB %.0f | frame %.0f" % (
          (c.lb_h * 3600 / 7).median(), (c.ub_h * 3600 / 7).median(),
          g.lb_s_l0.median(), g.ub_s_l0.median(),
          g.lb_s_l1.median(), g.ub_s_l1.median(), g.frame_s.median()))
print("elements coarse median", c.n_el.median(), "fine l0",
      g.n_el_l0.median(), "l1", g.n_el_l1.median())

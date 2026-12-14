"""Summary statistics for the Results text (local, read-only)."""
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
c = c.merge(pd.read_csv("water_table.csv"), on=["design", "scenario"])
c = c.merge(pd.read_csv(
    "../fig_design_results_src/scenario_forcing_main.csv"),
    on="scenario")
c = c.merge(pd.read_csv(
    "../data_lbcert_20261212/cases_lbcert.csv")[
        ["design", "scenario", "lb", "cls"]],
    on=["design", "scenario"])


def q(s):
    return (f"median {s.median():.4g}, IQR {s.quantile(.25):.4g}"
            f"-{s.quantile(.75):.4g}, range {s.min():.4g}"
            f"-{s.max():.4g}, n {s.count()}")


c["lbdrop"] = c.lb0 - c.lb_min
fin = c[c.nan_lb == 0]
print("LB frame0 - min:", q(fin.lbdrop))
print("argmin frame:", fin.lb_argmin.value_counts().sort_index()
      .to_dict())
for d in [0, 1, 2, 3, 7, 9, 15]:
    s = fin[fin.design == d]
    r = {k: np.corrcoef(s.lb_min, s[k])[0, 1]
         for k in ("level_m", "P_mm", "A_mm", "D_h")}
    b = np.polyfit(s.level_m, s.lb_min, 1)
    print(f"d{d:02d} n{len(s)} corr", {k: round(v, 2)
                                      for k, v in r.items()},
          "slope/m %.4f" % b[0],
          "R2 %.2f" % r["level_m"] ** 2,
          "wtc~level slope %.2f" % np.polyfit(
              s.level_m, s.wt_crest0, 1)[0],
          "corr drop~P %.2f" % np.corrcoef(s.lbdrop, s.P_mm)[0, 1])
p = fin[fin.beta == 25].pivot_table(index="scenario",
                                    columns="design",
                                    values="lb_min")
pw = c[c.beta == 25].pivot_table(index="scenario", columns="design",
                                 values="wt_crest0")
ps = c[c.beta == 25].pivot_table(index="scenario", columns="design",
                                 values="seep0")
for d in range(1, 8):
    print(f"d{d:02d}-d00 dLB", q((p[d] - p[0]).dropna()))
    print("        dWTcrest", q((pw[d] - pw[0]).dropna()))
    print("        dseep0", q((ps[d] - ps[0]).dropna()))
pump = c[c.q > 0]
print("pump fraction event:", q(pump.pump_event),
      "corr level %.2f" % np.corrcoef(pump.pump_event,
                                      pump.level_m)[0, 1])
for L in (0, 15, 30, 45):
    s = pump[(pump.L == L) & (pump.beta == 25)]
    lo = s[s.level_m < 48].pump_event
    hi = s[s.level_m > 52].pump_event
    print(f" pump L{L}", q(s.pump_event),
          "Hw<48 median %.3f, Hw>52 median %.3f" % (lo.median(),
                                                    hi.median()))
for L in (15, 30, 45):
    for qq in (0, 5e-6):
        s = c[(c.L == L) & (c.q == qq) & (c.beta == 25)]
        print(f" drain L{L} q{qq} qd0 (1e-6 m2/s)",
              q(s.qd0 * 1e6), "corr level %.2f" %
              np.corrcoef(s.qd0, s.level_m)[0, 1])
print("wb", q(c.wb), ">1e-6:", int((c.wb > 1e-6).sum()))
print("drift last year", q(c.drift_last), ">1e-3:",
      int((c.drift_last > 1e-3).sum()))
print("relaxed share %.4f (%d of %d); cases with any %.3f" % (
    c.relaxed.sum() / c.steps.sum(), c.relaxed.sum(),
    c.steps.sum(), (c.relaxed > 0).mean()))
hyd = c.elapsed_h - c.lb_h - c.ub_h
print("elapsed", q(c.elapsed_h), "total %.0f" % c.elapsed_h.sum(),
      "LB %.0f UB %.0f hyd %.0f" % (c.lb_h.sum(), c.ub_h.sum(),
                                    hyd.sum()))
print("per frame LB s", q(c.lb_h * 3600 / 7), "UB s",
      q(c.ub_h * 3600 / 7))
print("wt crest0", q(c.wt_crest0), "storm rise",
      q(c[[f"wt_crest{j}" for j in range(7)]].max(1) - c.wt_crest0))
print("wt x200 0", q(c.wt_x200_0))
print("seep0", q(c.seep0))

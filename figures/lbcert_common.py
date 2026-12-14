"""Shared data and cost model for the lower-bound certification figures.

Data: ``data_lbcert_20261212/`` = output of ``lb_cert.py`` run on
2026-12-11 (computation/RUNS.md), copied from
``computation/v3/results/lbcert_20261212``.

A case (design, scenario) is certified safe when the rigorous lower
bound of every analysis time is at least ``F_REQ``. ``lb = -1`` marks a
case whose lower-bound program had no finite solution (pit-floor
heave). ``ub_uncertified`` is the old upper bound, not certified, kept
only as an indication.
"""
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
from paths import FIGDATA

DATA = FIGDATA / "data_lbcert_20261212"
F_REQ = 1.30
P_MAX = 0.10

# Cost coefficients of the manuscript (Eq. cost, Sect. designs/costs)
H = 60.0          # wall height (m)
W = 1.0           # out-of-plane width (m)
C_EXC = 5.0       # excavation (USD m^-3)
C_D = 100.0       # drain (USD m^-1)
C_INST = 500.0    # well installation (USD)
C_E = 0.15        # energy tariff (USD kWh^-1)
H_NOM = 40.0      # nominal pumping head (m)
ETA = 0.65        # pump efficiency (-)
T_OP = 365 * 86400.0  # operating period (s)
RHO_G = 1000.0 * 9.81  # rho_w g0 (N m^-3)


def design_cost(beta, L, q):
    """Design cost C(x) in USD for a 1 m section (Eq. cost).

    .. math::
       C = c_{exc} W A_{st}(\\beta) + c_d L + C_{inst} 1\\{q>0\\}
           + c_e \\rho_w g_0 q W H_{nom} T_{op} / \\eta_p,

    with :math:`A_{st} = H^2 (\\cot\\beta - \\cot 35^\\circ) / 2`.
    """
    beta = np.asarray(beta, float); L = np.asarray(L, float)
    q = np.asarray(q, float)
    a_st = H ** 2 / 2 * (1 / np.tan(np.deg2rad(beta))
                         - 1 / np.tan(np.deg2rad(35.0)))
    e_kwh = RHO_G * q * W * H_NOM * T_OP / ETA / 3.6e6
    return (C_EXC * W * a_st + C_D * L + C_INST * (q > 0)
            + C_E * e_kwh)


def load():
    """Return (designs, cases) data frames with derived columns."""
    d = pd.read_csv(DATA / "designs_lbcert.csv")
    c = pd.read_csv(DATA / "cases_lbcert.csv")
    d["cost"] = design_cost(d.beta, d.L, d.q)
    d["pump"] = d.q > 0
    c["no_lb"] = c.lb < 0
    c["safe"] = c.cls == "safe"
    return d, c

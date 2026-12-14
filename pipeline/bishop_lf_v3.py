"""Low-fidelity model for the v3 study: simplified Bishop on the same groundwater fields
(saved <tag>_hydraulic.npz) with the same Davis-reduced strengths as the FELA bounds.
Writes one row per case: design, scenario, Bishop FS per frame and the minimum."""
import argparse, csv, json
from pathlib import Path
import numpy as np
from pit_model_v2 import graded_geometry
from pit_population_v2 import Population
from pit_bishop import safety as bishop
import pit_fela as FL


def case_lf(case, pop):
    hyd = np.load(case.with_name(f"{case.stem}_hydraulic.npz")); c = json.loads(case.read_text())
    beta = c["design"][0]; s = c["scenario_index"]
    mesh = graded_geometry(beta, c["h_surface"], c["grading"], c["h_max"])
    if mesh["nodes"].shape != hyd["nodes"].shape or not np.allclose(mesh["nodes"], hyd["nodes"]):
        raise ValueError(f"{case}: rebuilt mesh does not match the saved flow mesh")
    mat = pop.element_properties(s, mesh["nodes"], mesh["tri"])
    cc, phi = FL.davis(mat["c"], mat["phi"], c.get("davis_psi", 0.0))
    fs = [bishop(mesh, h, cc, phi)["fs"] for h in hyd["heads"]]
    return dict(design=c["design_index"], scenario=s, beta=beta, L=c["design"][1], q=c["design"][2],
                level_m=c["seasonal_level_m"], bishop_min=min(fs), bishop_frames=json.dumps([round(v, 4) for v in fs]),
                fela_lower=c["min_fs_interval"][0], fela_upper=c["min_fs_interval"][1])


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("--results", type=Path, required=True)
    p.add_argument("--population", type=Path, required=True); p.add_argument("--csv", type=Path, required=True)
    a = p.parse_args(); pop = Population(a.population); rows = []
    for case in sorted(a.results.glob("v3_d*_s*.json")):
        if case.name.endswith(".partial.json") or json.loads(case.read_text())["stage"] != "completed": continue
        rows.append(case_lf(case, pop)); print(case.name, round(rows[-1]["bishop_min"], 3), flush=True)
    with open(a.csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

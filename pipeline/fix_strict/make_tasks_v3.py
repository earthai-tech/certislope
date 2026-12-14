"""Build the task list for the next block of the v3 main study (sequential design).
Each line is "design scenario". A design is dropped once its failures alone prove it
infeasible (Clopper-Pearson 95% lower limit of fails/N above the target); cases that already
completed are skipped, so a block can be resubmitted safely."""
import argparse, json
from pathlib import Path
from collect_v3 import cp, verdict
from run_pit_case_v3 import designs_v3

if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("--results", type=Path, required=True)
    p.add_argument("--scenarios", type=int, nargs=2, required=True, metavar=("FIRST", "STOP"))
    p.add_argument("--target", type=float, default=.10); p.add_argument("--out", type=Path, required=True)
    p.add_argument("--delta", type=float, default=.05, help="overall wrong-elimination probability per design")
    p.add_argument("--looks", type=int, default=4, help="number of scenario blocks K")
    a = p.parse_args(); done, fails, n = set(), {}, {}
    for f in a.results.glob("v3_d*_s*.json"):
        if f.name.endswith(".partial.json"): continue
        c = json.loads(f.read_text())
        if c["stage"] != "completed": continue
        d, s = c["design_index"], c["scenario_index"]; done.add((d, s))
        n[d] = n.get(d, 0) + 1; fails[d] = fails.get(d, 0) + (verdict(*c["min_fs_interval"]) == "fail")
    dropped = [d for d in n if cp(fails[d], n[d], a=2 * a.delta / a.looks)[0] > a.target]   # one-sided level delta/K per look
    lines = [f"{d} {s}" for s in range(*a.scenarios) for d in range(len(designs_v3()))
             if d not in dropped and (d, s) not in done]
    a.out.write_text("\n".join(lines) + "\n")
    print(json.dumps(dict(tasks=len(lines), dropped_designs=sorted(dropped), completed_cases=len(done))))

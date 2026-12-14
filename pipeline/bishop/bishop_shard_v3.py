"""Run bishop_lf_v3.case_lf on one shard of the completed main cases.

usage: python bishop_shard_v3.py --shard K --nshards N
           [--design D] --results results/main
           --population population_main.npz --out bishop_20261212
Writes <out>/bishop_shard_K.csv (one row per completed case, columns of
bishop_lf_v3.case_lf). Cases are sorted by file name and taken as
cases[K::N]; with --design D only the cases of design D are used
(then pass --nshards 1 --shard D). A case that raises is logged and skipped (row omitted),
so the shard always finishes.
"""
import argparse
import csv
import json
import logging
import time
from pathlib import Path

from bishop_lf_v3 import case_lf
from pit_population_v2 import Population

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
p = argparse.ArgumentParser()
p.add_argument("--shard", type=int, required=True)
p.add_argument("--nshards", type=int, required=True)
p.add_argument("--design", type=int, default=None)
p.add_argument("--results", type=Path, required=True)
p.add_argument("--population", type=Path, required=True)
p.add_argument("--out", type=Path, required=True)
a = p.parse_args()
a.out.mkdir(parents=True, exist_ok=True)
pop = Population(a.population)
pattern = ("v3_d*_s*.json" if a.design is None
           else f"v3_d{a.design:02d}_s*.json")
cases = [c for c in sorted(a.results.glob(pattern))
         if not c.name.endswith(".partial.json")
         and json.loads(c.read_text())["stage"] == "completed"]
mine = cases if a.design is not None else cases[a.shard::a.nshards]
logging.info("shard %d/%d: %d of %d cases", a.shard, a.nshards,
             len(mine), len(cases))
rows = []
for case in mine:
    t = time.time()
    try:
        rows.append(case_lf(case, pop))
    except Exception as err:  # keep the shard alive; logged below
        logging.error("%s failed: %r", case.name, err)
        continue
    logging.info("%s bishop_min %.4f (%.1f s)", case.name,
                 rows[-1]["bishop_min"], time.time() - t)
if rows:
    with open(a.out / f"bishop_shard_{a.shard}.csv", "w",
              newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

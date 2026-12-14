"""Rebuild the v3 main-study population (n=128, KL seed 662607) and add its own seasonal-level
stream (seed 577215, U(45,55) m). Prints per-array SHA-256 so the copy can be checked."""
import hashlib, json, sys
from pathlib import Path
import numpy as np
from pit_population_v2 import generate
out = Path(sys.argv[1] if len(sys.argv) > 1 else "popmain")
generate(out, n=128, seed=662607)
d = dict(np.load(out / "population.npz")); n = len(d["forcing"])
d["level"] = 45.0 + 10.0 * np.random.default_rng(577215).uniform(size=n)
np.savez_compressed(out / "population.npz", **d)
m = json.loads((out / "population.json").read_text()); m.update(level_seed=577215, level_range_m=[45.0, 55.0])
(out / "population.json").write_text(json.dumps(m, indent=2))
print(json.dumps({k: hashlib.sha256(np.ascontiguousarray(v).tobytes()).hexdigest()[:16] for k, v in sorted(d.items())}))

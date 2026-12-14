"""Version-2 random fields: KL on a grid that resolves the 3 m vertical range.

Changes from version 1 (5 m isotropic grid, one row in the 5 m lateritic cover):
- reference grid 2.5 m horizontal x 1.0 m vertical (cell centres), so every
  horizon has >= 5 rows and the vertical range is sampled 3 points per range;
- properties are averaged over each element with a 6-point Gauss rule
  (arithmetic mean of c', tan(phi'), geometric mean of Ks), so material
  assignment converges under mesh refinement instead of point sampling.
Version-1 `pit_population.py` is left unchanged for archived results.
"""
from pathlib import Path
import argparse, json, time
import numpy as np
from scipy.linalg import eigh
from scipy.interpolate import RegularGridInterpolator
from scipy.special import expit
from pit_model import MAT, horizon

TOP = np.array([60., 55., 40., 20.]); BOT = np.array([55., 40., 20., -60.])


def generate(out, n=32, seed=314159, dx=2.5, dz=1.0, retention=.95, xr=(-120., 300.)):
    out = Path(out); out.mkdir(parents=True, exist_ok=True); tick = time.perf_counter()
    rng = np.random.default_rng(seed)
    x = np.arange(xr[0] + dx / 2, xr[1], dx)
    blocks, etas, weights, modes, grids = [], [], [], [], {}
    fields = {}
    for h in range(4):
        z = np.arange(BOT[h] + dz / 2, TOP[h], dz)
        X, Z = np.meshgrid(x, z)
        pts = np.column_stack([X.ravel() / 20., Z.ravel() / 3.])
        # Matérn-3/2 correlation, assembled in blocks to limit peak memory.
        C = np.empty((len(pts), len(pts)))
        for i in range(0, len(pts), 2048):
            d = np.sqrt(((pts[i:i + 2048, None, :] - pts[None, :, :]) ** 2).sum(-1))
            C[i:i + 2048] = (1 + np.sqrt(3) * d) * np.exp(-np.sqrt(3) * d)
        lam, V = eigh(C, overwrite_a=True, check_finite=False, driver="evr")
        lam = lam[::-1]; V = V[:, ::-1]
        rank = int(np.searchsorted(np.cumsum(lam), retention * lam.sum()) + 1)
        lam = lam[:rank]; V = V[:, :rank]; modes.append(rank)
        for prop in range(3):
            eta = rng.standard_normal((n, rank))
            fields[(h, prop)] = (eta @ (V * np.sqrt(lam)).T).reshape(n, len(z), len(x)).astype(np.float32)
            etas.append(eta); weights.append(lam / lam.sum() / 4); blocks.extend([prop] * rank)
        grids[h] = z
        del C, V
    forcing = np.column_stack([rng.uniform(40, 160, n), rng.uniform(6, 24, n),
                               rng.uniform(.25, .75, n), rng.uniform(0, 120, n)])
    arrays = dict(x=x, eta=np.column_stack(etas), weights=np.concatenate(weights),
                  blocks=np.array(blocks), forcing=forcing)
    for h in range(4):
        arrays[f"z{h}"] = grids[h]
        arrays[f"latent{h}"] = np.stack([fields[(h, p)] for p in range(3)], 1)
    np.savez_compressed(out / "population.npz", **arrays)
    meta = dict(version=2, n=n, seed=seed, dx_m=dx, dz_m=dz, retention=retention, modes_per_horizon=modes,
                rows_per_horizon=[len(grids[h]) for h in range(4)], synthetic=True,
                stage="pilot" if seed == 314159 else "main", runtime_s=time.perf_counter() - tick)
    (out / "population.json").write_text(json.dumps(meta, indent=2)); print(json.dumps(meta), flush=True)


# 6-point Gauss rule on triangles (degree 4), barycentric coordinates and weights
_A, _B = 0.445948490915965, 0.091576213509771
_GP = np.array([[_A, _A, 1 - 2 * _A], [_A, 1 - 2 * _A, _A], [1 - 2 * _A, _A, _A],
                [_B, _B, 1 - 2 * _B], [_B, 1 - 2 * _B, _B], [1 - 2 * _B, _B, _B]])
_GW = np.array([0.223381589678011] * 3 + [0.109951743655322] * 3)


class Population:
    def __init__(self, path):
        d = np.load(path); self.data = d; self.x = d["x"]; self.interp = {}
        for h in range(4):
            z = d[f"z{h}"]; lat = d[f"latent{h}"]
            self.interp[h] = (z, lat)
        self._cache = {}

    def latent_at(self, index, points, h):
        z, lat = self.interp[h]; out = np.empty((len(points), 3))
        q = np.column_stack([np.clip(points[:, 1], z[0], z[-1]), np.clip(points[:, 0], self.x[0], self.x[-1])])
        for p in range(3):
            key = (index, h, p)
            if key not in self._cache:
                self._cache[key] = RegularGridInterpolator((z, self.x), lat[index, p].astype(float))
            out[:, p] = self._cache[key](q)
        return out

    def element_properties(self, index, nodes, tri):
        """Element-averaged Ks (geometric), c' and tan(phi') (arithmetic)."""
        xy = nodes[tri]; cent = xy.mean(1); h = horizon(cent[:, 1]); ne = len(tri)
        logk = np.zeros(ne); c = np.zeros(ne); tanphi = np.zeros(ne)
        for g, w in zip(_GP, _GW):
            pts = (g[:, None] * xy).sum(1)
            v = np.empty((ne, 3))
            for hh in range(4):
                m = h == hh
                if m.any(): v[m] = self.latent_at(index, pts[m], hh)
            logk += w * (np.log(MAT["ks"][h]) + .70 * v[:, 0])
            c += w * MAT["c"][h] * np.exp(.25 * v[:, 1])
            tanphi += w * np.tan(np.deg2rad(MAT["phi"][h] - 8 + 16 * expit(.60 * v[:, 2])))
        return dict(ks=np.exp(logk), c=c, phi=np.rad2deg(np.arctan(tanphi)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("--out", type=Path, required=True)
    p.add_argument("--n", type=int, default=32); p.add_argument("--seed", type=int, default=314159)
    p.add_argument("--dx", type=float, default=2.5); p.add_argument("--dz", type=float, default=1.0)
    p.add_argument("--retention", type=float, default=.95)
    a = p.parse_args(); generate(a.out, a.n, a.seed, a.dx, a.dz, a.retention)

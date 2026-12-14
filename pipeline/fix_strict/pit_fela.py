"""Finite-element limit analysis (FELA) of strength-reduction factors.

Rigorous lower and upper bounds on the shear-strength-reduction factor of a
plane-strain Mohr-Coulomb slope with a zero effective tensile cutoff, for a
fixed hydraulic state. The two bounds bracket the exact collapse factor of the
continuum model (associated flow), so the discretisation error is measured
rather than assumed.

Lower bound (Sloan 1988; Makrodimopoulos and Martin 2006): linear stress
triangles, statically admissible stress discontinuities on every edge, exact
element equilibrium, traction-free exposed surface, yield enforced at the
nodes as second-order cones. Upper bound (Makrodimopoulos and Martin 2007):
six-node triangles with quadratic continuous velocity, linear strain rate,
associated flow at the vertices, exact dissipation integration.

Effective stress (tension positive): sigma' = sigma + u I, with
u = gamma_w * S_e * psi. Strength reduction divides c' and tan(phi') by F and
keeps the zero effective tensile cutoff. For each trial F one conic problem is
solved; a sign test classifies stable / collapse and bisection brackets the
critical F. Solver: Clarabel interior point.
"""
from __future__ import annotations
import time
import numpy as np
import scipy.sparse as sp
import clarabel

GAMMA_W = 9.81


# ----------------------------------------------------------------------------
# shared helpers
# ----------------------------------------------------------------------------
def _reduced(c, phi_deg, F):
    tanf = np.tan(np.deg2rad(phi_deg)) / F
    phif = np.arctan(tanf)
    return c / F, np.sin(phif), np.cos(phif)


def davis(c, phi_deg, psi_deg=0.0):
    """Davis (1968) reduced strengths emulating non-associated flow (dilation psi)
    in an associated limit analysis: beta = cos(psi)cos(phi)/(1 - sin(psi)sin(phi)),
    c* = beta c, tan(phi*) = beta tan(phi). Apply before strength reduction."""
    phi = np.deg2rad(np.asarray(phi_deg, float)); psi = np.deg2rad(psi_deg)
    beta = np.cos(psi) * np.cos(phi) / (1 - np.sin(psi) * np.sin(phi))
    return np.asarray(c, float) * beta, np.rad2deg(np.arctan(beta * np.tan(phi)))


def _solve(P, q, A, b, cones, settings=None):
    s = clarabel.DefaultSettings()
    s.verbose = bool(int(__import__("os").getenv("FELA_VERBOSE","0")))
    s.tol_gap_abs = 1e-9
    s.tol_gap_rel = 1e-9
    s.tol_feas = 1e-9
    s.max_iter = 400
    s.direct_solve_method = __import__('os').getenv('FELA_LDL','qdldl')
    if settings:
        for k, v in settings.items():
            setattr(s, k, v)
    sol = clarabel.DefaultSolver(P, q, A, b, cones, s).solve()
    if str(sol.status) != "Solved":
        # one retry with stronger regularisation and iterative refinement
        s.static_regularization_constant = 1e-7
        s.iterative_refinement_max_iter = 50
        s.max_iter = 800
        sol = clarabel.DefaultSolver(P, q, A, b, cones, s).solve()
    return sol


def _edges(tri):
    """Map each undirected edge -> list of (element, local a, local b)."""
    table = {}
    for e, row in enumerate(tri):
        for la, lb in ((0, 1), (1, 2), (2, 0)):
            key = tuple(sorted((int(row[la]), int(row[lb]))))
            table.setdefault(key, []).append((e, la, lb))
    return table


# ----------------------------------------------------------------------------
# lower bound
# ----------------------------------------------------------------------------
class LowerBound:
    """Statically admissible stress fields on linear discontinuous triangles."""

    def __init__(self, nodes, tri, gamma, free_edges, sref=100.0):
        self.nodes = np.asarray(nodes, float)
        self.tri = np.asarray(tri, int)
        self.gamma = np.asarray(gamma, float)
        self.sref = sref
        ne = len(self.tri)
        # 3 stresses x 3 nodes per element, plus one copy of the multiplier per
        # element (chained by equalities) to avoid a dense column in the KKT system
        self.nvar = 10 * ne
        self.alpha = 9 * ne
        xy = self.nodes[self.tri]
        x, z = xy[..., 0], xy[..., 1]
        area2 = (x[:, 1] - x[:, 0]) * (z[:, 2] - z[:, 0]) - (x[:, 2] - x[:, 0]) * (z[:, 1] - z[:, 0])
        if np.any(area2 <= 0):
            raise ValueError("Elements must be counter-clockwise")
        # dN_k/dx, dN_k/dz
        bx = np.stack([z[:, 1] - z[:, 2], z[:, 2] - z[:, 0], z[:, 0] - z[:, 1]], 1) / area2[:, None]
        bz = np.stack([x[:, 2] - x[:, 1], x[:, 0] - x[:, 2], x[:, 1] - x[:, 0]], 1) / area2[:, None]
        rows, cols, vals, rhs = [], [], [], []
        r = 0
        # element equilibrium (stresses scaled by sref)
        for e in range(ne):
            for k in range(3):
                base = 9 * e + 3 * k
                rows += [r, r, r + 1, r + 1]
                cols += [base + 0, base + 2, base + 2, base + 1]
                vals += [bx[e, k], bz[e, k], bx[e, k], bz[e, k]]
            # body force scales with the weight multiplier lambda (variable self.alpha)
            rows.append(r + 1); cols.append(self.alpha + e); vals.append(-self.gamma[e] / sref)
            rhs += [0.0, 0.0]
            r += 2
        # Interelement traction continuity and free-surface tractions. These rows
        # only couple stresses at one geometric node, so they are assembled per
        # node and reduced to an orthonormal row basis (rank-revealing SVD):
        # collinear free-surface nodes and corners otherwise give dependent rows.
        free = {tuple(sorted(map(int, edge))) for edge in free_edges}
        def local(e, node):
            return 9 * e + 3 * int(np.flatnonzero(self.tri[e] == node)[0])
        per_node = {}
        for key, owners in _edges(self.tri).items():
            pa, pb = self.nodes[key[0]], self.nodes[key[1]]
            t = pb - pa
            nx, nz = np.array([t[1], -t[0]]) / np.linalg.norm(t)
            cn = np.array([nx * nx, nz * nz, 2 * nx * nz])
            ct = np.array([-nx * nz, nx * nz, nx * nx - nz * nz])
            for node in key:
                lst = per_node.setdefault(int(node), [])
                if len(owners) == 2:
                    (e1, _, _), (e2, _, _) = owners
                    b1, b2 = local(e1, node), local(e2, node)
                    for coef in (cn, ct):
                        lst.append({b1: coef, b2: -coef})
                elif key in free:
                    b1 = local(owners[0][0], node)
                    for coef in (cn, ct):
                        lst.append({b1: coef})
        self.dropped = 0
        for node, lst in per_node.items():
            if not lst: continue
            bases = sorted({bb for row in lst for bb in row})
            pos = {bb: i for i, bb in enumerate(bases)}
            M = np.zeros((len(lst), 3 * len(bases)))
            for i, row in enumerate(lst):
                for bb, coef in row.items():
                    M[i, 3 * pos[bb]:3 * pos[bb] + 3] += coef
            _, sv, vt = np.linalg.svd(M, full_matrices=False)
            k = int((sv > 1e-10 * max(sv[0], 1e-300)).sum())
            self.dropped += len(lst) - k
            for i in range(k):
                nzc = np.flatnonzero(np.abs(vt[i]) > 1e-14)
                rows += [r] * len(nzc)
                cols += [bases[j // 3] + j % 3 for j in nzc]
                vals += list(vt[i, nzc])
                rhs.append(0.0)
                r += 1
        for e in range(ne - 1):
            rows += [r, r]; cols += [self.alpha + e, self.alpha + e + 1]; vals += [1.0, -1.0]; rhs.append(0.0); r += 1
        self.Aeq = sp.csc_matrix((vals, (rows, cols)), shape=(r, self.nvar))
        self.beq = np.array(rhs)

    def margin(self, c, phi_deg, u_nodal, F, cap=10.0, tension=True, t0=0.0):
        """Largest weight multiplier lambda (unit weights and pore pressures scaled
        together) for which a statically admissible stress field exists with the
        reduced strengths c/F, tan(phi)/F. Stable at F iff lambda >= 1."""
        ne = len(self.tri)
        cF, sinF, cosF = _reduced(np.asarray(c, float), np.asarray(phi_deg, float), F)
        u = np.asarray(u_nodal, float)[self.tri] / self.sref        # (ne,3)
        cF = cF / self.sref; t0 = t0 / self.sref
        a = self.alpha
        e_idx = np.repeat(np.arange(ne), 3); k_idx = np.tile(np.arange(3), ne)
        base = 9 * e_idx + 3 * k_idx; uu = u[e_idx, k_idx]; sn = sinF[e_idx]
        nc = 3 * ne
        blocks_r, blocks_c, blocks_v, rhs = [], [], [], []
        def cone(offset, coef_s, coef_l, b0):
            r0 = offset + 3 * np.arange(nc)
            blocks_r.extend([r0, r0, r0, r0 + 1, r0 + 1, r0 + 2])
            blocks_c.extend([base, base + 1, a + e_idx, base, base + 1, base + 2])
            blocks_v.extend([coef_s, coef_s, coef_l, -np.ones(nc), np.ones(nc), -2 * np.ones(nc)])
            b = np.zeros(3 * nc); b[0::3] = b0; rhs.append(b)
        # Mohr-Coulomb: ||(sx-sz, 2txz)|| <= 2c cos - (sx+sz) sin - 2 lambda u sin
        cone(0, sn, 2 * uu * sn, 2 * (cF * cosF)[e_idx])
        ncone = nc
        if tension:   # zero effective tension: ||.|| <= -(sx+sz) - 2 lambda u + 2 t0
            cone(3 * nc, np.ones(nc), 2 * uu, 2 * t0 * np.ones(nc)); ncone += nc
        Acone = sp.csc_matrix((np.concatenate(blocks_v), (np.concatenate(blocks_r), np.concatenate(blocks_c))),
                              shape=(3 * ncone, self.nvar))
        capm = sp.csc_matrix(([1.0, -1.0], ([0, 1], [a, a])), shape=(2, self.nvar))
        A = sp.vstack([self.Aeq, capm, Acone]).tocsc()
        bvec = np.concatenate([self.beq, [cap, 0.0], np.concatenate(rhs)])
        cones = [clarabel.ZeroConeT(self.Aeq.shape[0]), clarabel.NonnegativeConeT(2)]
        cones += [clarabel.SecondOrderConeT(3)] * ncone
        q = np.zeros(self.nvar); q[a] = -1.0
        P = sp.csc_matrix((self.nvar, self.nvar))
        sol = _solve(P, q, A, bvec, cones)
        status = str(sol.status)
        if status != "Solved":                    # only a converged stress field certifies a lower bound
            return dict(lam=np.nan, status=status, x=None)
        x = np.array(sol.x)
        return dict(lam=float(x[a]), status=status, x=x)


# ----------------------------------------------------------------------------
# upper bound
# ----------------------------------------------------------------------------
def _p2(nodes, tri):
    nodes = list(map(tuple, nodes)); mid = {}; six = []
    for row in tri:
        extra = []
        for a, b in ((row[0], row[1]), (row[1], row[2]), (row[2], row[0])):
            key = tuple(sorted((int(a), int(b))))
            if key not in mid:
                mid[key] = len(nodes)
                nodes.append(tuple((np.array(nodes[a]) + np.array(nodes[b])) / 2))
            extra.append(mid[key])
        six.append([*row, *extra])
    return np.array(nodes), np.array(six, int)


class UpperBound:
    """Kinematically admissible quadratic velocity fields, associated flow."""

    def __init__(self, nodes, tri, gamma, fixed_nodes_fn, roller_x_fn):
        self.nodes3 = np.asarray(nodes, float)
        self.tri = np.asarray(tri, int)
        self.gamma = np.asarray(gamma, float)
        self.n6, self.t6 = _p2(self.nodes3, self.tri)
        nn = len(self.n6); ne = len(self.tri)
        self.nv = 2 * nn
        x, z = self.n6[:, 0], self.n6[:, 1]
        fixed = fixed_nodes_fn(x, z); rollx = roller_x_fn(x, z)
        self.free = np.ones(self.nv, bool)
        self.free[2 * np.flatnonzero(fixed)] = False
        self.free[2 * np.flatnonzero(fixed) + 1] = False
        self.free[2 * np.flatnonzero(rollx)] = False
        self.vmap = -np.ones(self.nv, int)
        self.vmap[self.free] = np.arange(self.free.sum())
        self.nfree = int(self.free.sum())
        # geometry
        xy = self.nodes3[self.tri]
        X, Z = xy[..., 0], xy[..., 1]
        area2 = (X[:, 1] - X[:, 0]) * (Z[:, 2] - Z[:, 0]) - (X[:, 2] - X[:, 0]) * (Z[:, 1] - Z[:, 0])
        if np.any(area2 <= 0):
            raise ValueError("Elements must be counter-clockwise")
        self.area = area2 / 2
        dLx = np.stack([Z[:, 1] - Z[:, 2], Z[:, 2] - Z[:, 0], Z[:, 0] - Z[:, 1]], 1) / area2[:, None]
        dLz = np.stack([X[:, 2] - X[:, 1], X[:, 0] - X[:, 2], X[:, 1] - X[:, 0]], 1) / area2[:, None]
        # Quadratic shape-function gradients evaluated at the three vertices.
        # N_i = L_i(2L_i-1); N_{3+m} = 4 L_a L_b for edges (0,1),(1,2),(2,0)
        edges = ((0, 1), (1, 2), (2, 0))
        B = np.zeros((ne, 3, 3, 12))  # element, vertex, strain comp, local dof
        for v in range(3):
            L = np.zeros(3); L[v] = 1.0
            for i in range(3):
                gx = (4 * L[i] - 1) * dLx[:, i]; gz = (4 * L[i] - 1) * dLz[:, i]
                self._fill(B, v, i, gx, gz)
            for m, (a, b) in enumerate(edges):
                gx = 4 * (L[a] * dLx[:, b] + L[b] * dLx[:, a])
                gz = 4 * (L[a] * dLz[:, b] + L[b] * dLz[:, a])
                self._fill(B, v, 3 + m, gx, gz)
        self.B = B

    @staticmethod
    def _fill(B, v, i, gx, gz):
        B[:, v, 0, 2 * i] = gx          # eps_x = dvx/dx
        B[:, v, 1, 2 * i + 1] = gz      # eps_z = dvz/dz
        B[:, v, 2, 2 * i] = gz          # gamma = dvx/dz + dvz/dx
        B[:, v, 2, 2 * i + 1] = gx

    def margin(self, c, phi_deg, u_nodal, F, tension=True):
        """Collapse weight multiplier: min plastic dissipation over mechanisms with
        unit power of the scaled loads (self-weight plus pore pressure).
        Stable at F iff lambda >= 1 (no admissible mechanism at unit weights)."""
        ne = len(self.tri)
        c = np.asarray(c, float); phi = np.asarray(phi_deg, float)
        _, sinF, _ = _reduced(c, phi, F)
        ccot = c / np.tan(np.deg2rad(phi))   # c cot(phi) is invariant under strength reduction
        u = np.asarray(u_nodal, float)[self.tri]
        nf = self.nfree
        oMC = nf; oT = nf + 9 * ne; nvar = oT + 9 * ne
        E = np.arange(ne)
        q = np.zeros(nvar)
        for k in range(3):   # dissipation ccot * A/3 * tr(eMC) at each vertex
            q[oMC + 9 * E + 3 * k] += ccot * self.area / 3
            q[oMC + 9 * E + 3 * k + 1] += ccot * self.area / 3
        # load power row: gravity  -int gamma v_z  +  pore pressure  int u tr(eps)
        load = np.zeros(nvar)
        lump = np.zeros(self.nv)
        np.add.at(lump, (2 * self.t6[:, 3:] + 1).ravel(), np.repeat(self.gamma * self.area / 3, 3))
        load[:nf] -= lump[self.free]
        M = (np.ones((3, 3)) + np.eye(3)) / 12
        w_tr = (u @ M) * self.area[:, None]
        for base in (oMC, oT):
            for k in range(3):
                load[base + 9 * E + 3 * k] += w_tr[:, k]
                load[base + 9 * E + 3 * k + 1] += w_tr[:, k]
        # compatibility  B v - eMC - eT = 0
        dofs = np.stack([2 * self.t6, 2 * self.t6 + 1], -1).reshape(ne, 12)
        fm = self.vmap[dofs]
        rr, cc, vv = [], [], []
        for k in range(3):
            for s_ in range(3):
                row_id = 9 * E + 3 * k + s_
                Bk = self.B[:, k, s_, :]
                mask = (Bk != 0) & (fm >= 0)
                ee, jj = np.nonzero(mask)
                rr.append(row_id[ee]); cc.append(fm[ee, jj]); vv.append(Bk[ee, jj])
                rr.append(row_id); cc.append(oMC + row_id); vv.append(-np.ones(ne))
                rr.append(row_id); cc.append(oT + row_id); vv.append(-np.ones(ne))
        neq = 9 * ne
        Aeq = sp.csc_matrix((np.concatenate(vv), (np.concatenate(rr), np.concatenate(cc))), shape=(neq, nvar))
        # Unit load power without a dense row: per-element powers p_e and a
        # cumulative chain s_e = s_{e-1} + p_e, s_{ne-1} = 1 (extra variables appended).
        op = nvar; os_ = nvar + ne; nvar = nvar + 2 * ne
        q = np.concatenate([q, np.zeros(2 * ne)])
        Aeq = sp.hstack([Aeq, sp.csc_matrix((neq, 2 * ne))]).tocsc()
        owner = np.full(len(load), -1)
        # owner element of each load coefficient: velocities -> per-element midside lumps
        lr, lc, lv = [], [], []
        mids = 2 * self.t6[:, 3:] + 1
        fmid = self.vmap[mids]
        ee, kk = np.nonzero(fmid >= 0)
        lr.append(ee); lc.append(fmid[ee, kk]); lv.append(-(self.gamma * self.area / 3)[ee])
        for base in (oMC, oT):
            for k in range(3):
                for s2 in (0, 1):
                    lr.append(E); lc.append(base + 9 * E + 3 * k + s2); lv.append(w_tr[:, k])
        lr.append(E); lc.append(op + E); lv.append(-np.ones(ne))
        Apow = sp.csc_matrix((np.concatenate(lv), (np.concatenate(lr), np.concatenate(lc))), shape=(ne, nvar))
        cr = [0, 0]; cc2 = [os_, op]; cv = [1.0, -1.0]
        for e in range(1, ne):
            cr += [e, e, e]; cc2 += [os_ + e, os_ + e - 1, op + e]; cv += [1.0, -1.0, -1.0]
        cr.append(ne); cc2.append(os_ + ne - 1); cv.append(1.0)
        Achain = sp.csc_matrix((cv, (cr, cc2)), shape=(ne + 1, nvar))
        bchain = np.zeros(ne + 1); bchain[-1] = 1.0
        blocks = [Aeq, Apow, Achain]; bvec = [np.zeros(neq), np.zeros(ne), bchain]
        cones = [clarabel.ZeroConeT(neq + 2 * ne + 1)]
        if not tension:
            blocks.append(sp.csc_matrix((np.ones(9 * ne), (np.arange(9 * ne), oT + np.arange(9 * ne))), shape=(9 * ne, nvar)))  # noqa
            bvec.append(np.zeros(9 * ne)); cones.append(clarabel.ZeroConeT(9 * ne))
        # cones: MC ||(ex-ez, g)|| <= (ex+ez)/sin(phi_F) ; tension PSD ||(ex-ez, g)|| <= ex+ez
        sets = [(oMC, 1.0 / sinF)] + ([(oT, np.ones(ne))] if tension else [])
        for base, sfac in sets:
            j = base + 9 * np.repeat(E, 3) + 3 * np.tile(np.arange(3), ne)
            sf = np.repeat(sfac, 3); n3 = 3 * ne; r0 = 3 * np.arange(n3)
            rows = np.concatenate([r0, r0, r0 + 1, r0 + 1, r0 + 2])
            cols = np.concatenate([j, j + 1, j, j + 1, j + 2])
            vals = np.concatenate([-sf, -sf, -np.ones(n3), np.ones(n3), -np.ones(n3)])
            blocks.append(sp.csc_matrix((vals, (rows, cols)), shape=(3 * n3, nvar)))
            bvec.append(np.zeros(3 * n3)); cones += [clarabel.SecondOrderConeT(3)] * n3
        A = sp.vstack(blocks).tocsc(); bb = np.concatenate(bvec)
        P = sp.csc_matrix((nvar, nvar))
        sol = _solve(P, q, A, bb, cones)
        status = str(sol.status)
        if status != "Solved":                    # an inexact mechanism can under-estimate the dissipation
            return dict(lam=np.nan, status=status, x=None)
        x = np.array(sol.x)
        return dict(lam=float(sol.obj_val), status=status, x=x, nfree=nf)


# ----------------------------------------------------------------------------
# root finding on lambda(F) = 1
# ----------------------------------------------------------------------------
def critical_factor(lam_of_F, lo, hi, tol, floor=0.2, ceiling=6.0, max_eval=25, nan_stable=False):
    """lambda(F) is non-increasing in F. Returns ([F_lo, F_hi], trace) with
    lambda(F_lo) >= 1 > lambda(F_hi), using an Illinois false-position bracket."""
    trace = []
    if not np.isfinite(lo) or lo <= 0: lo = 1.0          # a NaN guess made the loop below run forever
    if not np.isfinite(hi) or hi <= lo: hi = max(1.8, 1.25 * lo)
    def g(F):
        lam = lam_of_F(F); trace.append((float(F), float(lam)))
        if not np.isfinite(lam) and nan_stable: return 1e3     # UB: a failed solve shows no mechanism (finite, so the bracket logic treats it as stable)
        return lam - 1.0
    glo = g(lo)
    while not (np.isfinite(glo) and glo >= 0):
        hi, ghi = lo, glo; lo = lo / 1.25
        if lo < floor: return [np.nan, hi], trace
        glo = g(lo)
    ghi = g(hi)
    while np.isfinite(ghi) and ghi >= 0:
        lo, glo = hi, ghi; hi = hi * 1.25
        if hi > ceiling: return [lo, np.inf], trace
        ghi = g(hi)
    side = 0
    while hi - lo > tol and len(trace) < max_eval:
        if np.isfinite(ghi) and np.isfinite(glo) and glo != ghi:
            F = hi - ghi * (hi - lo) / (ghi - glo)
            F = min(max(F, lo + 0.1 * (hi - lo)), hi - 0.1 * (hi - lo))
        else:
            F = 0.5 * (lo + hi)
        gF = g(F)
        if np.isfinite(gF) and gF >= 0:
            lo, glo = F, gF
            if side == -1: ghi *= 0.5
            side = -1
        else:
            hi, ghi = F, gF
            if side == 1: glo *= 0.5
            side = 1
    return [lo, hi], trace


def bounds(nodes, tri, gamma, c, phi, u_nodal, free_edges, fixed_fn, roller_fn,
           tol=0.005, guess=(1.0, 2.0), which=("lower", "upper"), tension=True):
    out = {}
    if "lower" in which:
        t = time.perf_counter(); lb = LowerBound(nodes, tri, gamma, free_edges)
        status = []
        def lam(F):
            r = lb.margin(c, phi, u_nodal, F, tension=tension); status.append(r["status"]); return r["lam"]
        interval, trace = critical_factor(lam, guess[0], guess[1], tol)
        out["lower"] = dict(F_stable=interval[0], F_infeasible=interval[1], trace=trace,
                            solver_failure=bool(any(not np.isfinite(v) for _, v in trace)),
                            runtime_s=time.perf_counter() - t, n_elements=len(tri), statuses=status)
    if "upper" in which:
        t = time.perf_counter(); ub = UpperBound(nodes, tri, gamma, fixed_fn, roller_fn)
        status = []
        def lam(F):
            r = ub.margin(c, phi, u_nodal, F, tension=tension); status.append(r["status"]); return r["lam"]
        lo = out.get("lower", {}).get("F_stable", guess[0])
        lo = guess[0] if not np.isfinite(lo) else lo
        interval, trace = critical_factor(lam, lo, max(guess[1], lo * 1.1), tol, nan_stable=True)
        out["upper"] = dict(F_no_mechanism=interval[0], F_mechanism=interval[1], trace=trace,
                            solver_failure=bool(any(not np.isfinite(v) for _, v in trace)),
                            runtime_s=time.perf_counter() - t, n_dofs=ub.nfree, statuses=status)
    return out


# ----------------------------------------------------------------------------
# mesh grading and adaptive refinement (triangle 'r' switch)
# ----------------------------------------------------------------------------
def refine(nodes, tri, target_area, segments=None, markers=None, quality=28):
    """Refine an existing conforming mesh so element areas <= target_area (per element)."""
    import triangle
    data = dict(vertices=np.asarray(nodes, float), triangles=np.asarray(tri, int),
                triangle_max_area=np.asarray(target_area, float))
    if segments is not None:
        data["segments"] = np.asarray(segments, int)
    if markers is not None:
        data["triangle_attributes"] = np.asarray(markers, float)[:, None]
    out = triangle.triangulate(data, f"rpq{quality}aA")
    n = np.asarray(out["vertices"]); t = np.asarray(out["triangles"], int)
    xy = n[t]; s = np.cross(np.c_[xy[:, 1] - xy[:, 0], np.zeros(len(t))], np.c_[xy[:, 2] - xy[:, 0], np.zeros(len(t))])[:, 2]
    t[s < 0] = t[s < 0][:, [0, 2, 1]]
    attr = np.asarray(out.get("triangle_attributes", np.zeros((len(t), 1))))[:, 0]
    return n, t, attr


def element_dissipation(ub, x, c, phi):
    """Per-element plastic dissipation from an upper-bound solution vector."""
    ne = len(ub.tri); oMC = ub.nfree
    e = x[oMC:oMC + 9 * ne].reshape(ne, 3, 3)
    ccot = np.asarray(c) / np.tan(np.deg2rad(np.asarray(phi)))
    return ccot * ub.area / 3 * (e[:, :, 0] + e[:, :, 1]).sum(1)

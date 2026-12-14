def sub(p, old, new):
    s = open(p).read(); assert s.count(old) == 1, (p, old[:70]); open(p, 'w').write(s.replace(old, new))
F = 'pit_fela.py'
sub(F, '''    sol = clarabel.DefaultSolver(P, q, A, b, cones, s).solve()
    if str(sol.status) not in ("Solved", "AlmostSolved"):''', '''    sol = clarabel.DefaultSolver(P, q, A, b, cones, s).solve()
    if str(sol.status) != "Solved":''')
sub(F, '''        status = str(sol.status)
        if status not in ("Solved", "AlmostSolved"):
            return dict(lam=np.nan, status=status, x=None)
        x = np.array(sol.x)
        return dict(lam=float(x[a]), status=status, x=x)''', '''        status = str(sol.status)
        if status != "Solved":                    # only a converged stress field certifies a lower bound
            return dict(lam=np.nan, status=status, x=None)
        x = np.array(sol.x)
        return dict(lam=float(x[a]), status=status, x=x)''')
sub(F, '''        status = str(sol.status)
        if status not in ("Solved", "AlmostSolved"):
            return dict(lam=np.nan, status=status, x=None)
        x = np.array(sol.x)
        return dict(lam=float(sol.obj_val), status=status, x=x, nfree=nf)''', '''        status = str(sol.status)
        if status != "Solved":                    # an inexact mechanism can under-estimate the dissipation
            return dict(lam=np.nan, status=status, x=None)
        x = np.array(sol.x)
        return dict(lam=float(sol.obj_val), status=status, x=x, nfree=nf)''')
sub(F, '''def critical_factor(lam_of_F, lo, hi, tol, floor=0.2, ceiling=6.0, max_eval=25):''',
    '''def critical_factor(lam_of_F, lo, hi, tol, floor=0.2, ceiling=6.0, max_eval=25, nan_stable=False):''')
sub(F, '''    def g(F):
        lam = lam_of_F(F); trace.append((float(F), float(lam))); return lam - 1.0''', '''    def g(F):
        lam = lam_of_F(F); trace.append((float(F), float(lam)))
        if not np.isfinite(lam) and nan_stable: return 1e3     # UB: a failed solve shows no mechanism (finite, so the bracket logic treats it as stable)
        return lam - 1.0''')
sub(F, '''        interval, trace = critical_factor(lam, lo, max(guess[1], lo * 1.1), tol)''',
    '''        interval, trace = critical_factor(lam, lo, max(guess[1], lo * 1.1), tol, nan_stable=True)''')
R = 'run_pit_case_v3.py'
sub(R, '''        history.append(dict(level=level, n_elements=int(len(tri)), lower=lb, upper=ub,
                            lb_runtime_s=res["lower"]["runtime_s"], ub_runtime_s=res["upper"]["runtime_s"]))''',
    '''        history.append(dict(level=level, n_elements=int(len(tri)), lower=lb, upper=ub,
                            lb_runtime_s=res["lower"]["runtime_s"], ub_runtime_s=res["upper"]["runtime_s"],
                            lb_statuses=res["lower"]["statuses"], ub_statuses=res["upper"]["statuses"],
                            lb_trace=res["lower"]["trace"], ub_trace=res["upper"]["trace"]))''')
print("patched strict")

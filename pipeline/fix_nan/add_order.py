p='refine_v3.py';s=open(p).read()
def sub(old,new):
    global s; assert s.count(old)==1,old[:50]; s=s.replace(old,new)
sub('def refine(case_json, population, out, h_surface=1., grading=.5, h_max=12., tol=.01, max_adapt=1):',
    'def refine(case_json, population, out, h_surface=1., grading=.5, h_max=12., tol=.01, max_adapt=1, order="time"):')
sub('''        for j, f in enumerate(case["frames"]):''','''        idx = list(range(len(case["frames"])))
        if order == "ub":      # most critical frame first (lowest coarse upper bound): a failure is proven as early as possible
            idx.sort(key=lambda j: (case["frames"][j]["upper"] if np.isfinite(case["frames"][j]["upper"]) else np.inf))
        for j in idx:
            f = case["frames"][j]''')
sub('''    p.add_argument("--max-adapt", type=int, default=1)''','''    p.add_argument("--max-adapt", type=int, default=1)
    p.add_argument("--order", choices=["time", "ub"], default="time", help="frame order; 'ub' = lowest coarse UB first")''')
sub('''    refine(case, a.population, a.out, a.h_surface, a.grading, a.h_max, a.tol, a.max_adapt)''','''    refine(case, a.population, a.out, a.h_surface, a.grading, a.h_max, a.tol, a.max_adapt, a.order)''')
open(p,'w').write(s)

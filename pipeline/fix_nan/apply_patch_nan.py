"""Apply the NaN-guess fix to copies of pit_fela.py, run_pit_case_v3.py, refine_v3.py, collect_v3.py in the cwd."""
def sub(p, old, new):
    s = open(p).read(); assert s.count(old) == 1, (p, old[:60]); open(p, 'w').write(s.replace(old, new))
sub('pit_fela.py', '''    trace = []
    def g(F):''', '''    trace = []
    if not np.isfinite(lo) or lo <= 0: lo = 1.0          # a NaN guess made the loop below run forever
    if not np.isfinite(hi) or hi <= lo: hi = max(1.8, 1.25 * lo)
    def g(F):''')
sub('run_pit_case_v3.py', '''        guess = (max(lb - 0.02, 0.3), ub + 0.02)''', '''        guess = (max(lb - 0.02, 0.3) if np.isfinite(lb) else guess[0], ub + 0.02 if np.isfinite(ub) else guess[1])''')
sub('run_pit_case_v3.py', '''            guess = (max(r["lower"] - 0.05, .3), r["upper"] + 0.05)''', '''            guess = (max(r["lower"] - 0.05, .3) if np.isfinite(r["lower"]) else guess[0],
                     r["upper"] + 0.05 if np.isfinite(r["upper"]) else guess[1])''')
sub('run_pit_case_v3.py', '''        min_interval = [float(np.nanmin(lows)), float(np.nanmin(ups))]''', '''        # a frame whose lower bound failed (NaN) leaves the case lower bound unknown: NaN, never "safe"
        min_interval = [float(np.min(lows)), float(np.nanmin(ups))]''')
sub('refine_v3.py', '''                             (max(f["lower"] - .05, .3), f["upper"] + .05), psi)''', '''                             (max(f["lower"] - .05, .3) if np.isfinite(f["lower"]) else 1.0, f["upper"] + .05 if np.isfinite(f["upper"]) else 1.8), psi)''')
sub('refine_v3.py', '''lower=max(r["lower"], f["lower"]), upper=min(r["upper"], f["upper"]),''', '''lower=float(np.fmax(r["lower"], f["lower"])), upper=float(np.fmin(r["upper"], f["upper"])),''')
sub('refine_v3.py', '''        lo = min(f["lower"] for f in frames); hi = min(f["upper"] for f in frames)''', '''        lo = float(np.min([f["lower"] for f in frames])); hi = float(np.nanmin([f["upper"] for f in frames]))''')
sub('collect_v3.py', '''        lo, hi = c["min_fs_interval"]; src = "coarse"''', '''        lo, hi = c["min_fs_interval"]; src = "coarse"
        nan_lb_frames = sum(1 for fr in c.get("frames", []) if not (fr["lower"] == fr["lower"]))
        if nan_lb_frames: lo = float("nan")                  # lower bound unknown in at least one frame''')
sub('collect_v3.py', '''            lo, hi = json.loads(r.read_text())["min_fs_interval"]; src = "refined"''', '''            rj = json.loads(r.read_text()); lo, hi = rj["min_fs_interval"]; src = "refined"
            nan_lb_frames = sum(1 for fr in rj.get("frames", []) if not (fr["lower"] == fr["lower"]))
            if nan_lb_frames: lo = float("nan")''')
sub('collect_v3.py', '''                          verdict=verdict(lo, hi),''', '''                          verdict=verdict(lo, hi), nan_lb_frames=nan_lb_frames,''')
print("patched")

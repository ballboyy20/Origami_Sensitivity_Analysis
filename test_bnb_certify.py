"""
test_bnb_certify.py

Checks the bound-only certificate search, BranchAndBound.run(certify=...)
(KINEMATIC_COUPLING_SUMMARY.md sec 7.20), against exhaustive data: every
design's own leaf bound (SetEvaluator.bound, with the B&B margin) and
achieved lambda_min (SetEvaluator.evaluate, best of 5 restarts).

A node's bound can be BELOW the leaf bounds of designs under it (bounds
depend on the reference angles), so the certificate may be tighter than
the largest leaf bound and need not equal it. What must hold:

  'max' mode
    A  complete, and certified UB <= largest leaf bound (never looser
       than bounding every design separately)
    B  certified UB >= every design's achieved lambda_min (validity)
    C  every listed leaf has bound > certify_start and is one of the
       designs; the UB is the largest listed bound
  fixed level L (one level between the median design and the optimum, one
  just below the optimum)
    D  every design whose achieved lambda_min exceeds L is listed
       (validity: nothing above L can be missed)
    E  every listed design's leaf bound exceeds L
    F  certified UB = max(L, listed bounds)
  start above the largest leaf bound
    G  returns the start itself, nothing listed

Systems: two-panel mixed 3 sites (10 designs) and 6 sites (336) by
default; `birdsfoot` adds birds-foot all-V, 9 of 12 (220 designs; the
achieved values take ~1 h on the laptop).

Run: python -u test_bnb_certify.py [birdsfoot]
"""
import sys, os, time

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from coupling_types import TypedCandidates
from two_panel_six_sites import build_six_site_system, START_THETAS_DEG as TP6_THETAS
from interactive_optimizer import (build_system, ARBITRARY_START_THETAS_DEG,
                                   build_birdsfoot_system, BIRDSFOOT_START_THETAS_DEG)
from itertools import combinations
import mixed_types_validation as mtv
from swap_search import SetEvaluator
from branch_and_bound import BranchAndBound

MARGIN = 3e-4
REL = 1e-9          # float slack in comparisons


def exhaustive(ev, designs):
    """{design: (margined leaf bound, achieved lambda_min)} for bounded designs."""
    out = {}
    for d in designs:
        d = tuple(sorted(int(i) for i in d))
        s, b, _ = ev.bound(d)
        if s != 'bounded':
            continue
        r = ev.evaluate(d)
        out[d] = (b * (1 + MARGIN), r['lambda_min'] if r['feasible'] else 0.0)
    return out


def check(name, ev, designs, bnb_kwargs):
    t0 = time.perf_counter()
    data = exhaustive(ev, designs)
    bmax = max(b for b, _ in data.values())
    lmax = max(l for _, l in data.values())
    print(f"{name}: {len(designs)} designs, {len(data)} full rank; largest leaf bound "
          f"{bmax:.6f}, best achieved {lmax:.6f} ({time.perf_counter() - t0:.0f}s)", flush=True)
    ok_all = True

    def report(label, ok, extra):
        nonlocal ok_all
        ok_all &= ok
        print(f"  {label}: {extra} -> {'PASS' if ok else 'FAIL'}", flush=True)

    r = BranchAndBound(ev, **bnb_kwargs).run(certify='max')
    ub, listed = r['certified_upper_bound'], r['leaves_above']
    a = r['complete'] and ub <= bmax * (1 + REL)
    b = all(l <= ub * (1 + REL) for _, l in data.values())
    c = (all(tuple(e['active']) in data and e['bound'] > 0 for e in listed)
         and abs(ub - max(e['bound'] for e in listed)) <= REL * ub)
    report("max", a and b and c,
           f"UB {ub:.6f} ({ub / bmax - 1:+.2%} vs. largest leaf bound, {ub / lmax - 1:+.2%} vs. "
           f"best achieved); A {a} B {b} C {c}; nodes {r['stats']['nodes']}, leaves bounded "
           f"{r['stats']['leaves'] - r['stats']['leaves_infeasible']} of {len(data)}, "
           f"{r['elapsed_sec']:.0f}s")

    lvals = sorted(l for _, l in data.values())
    for L in (0.5 * (lvals[len(lvals) // 2] + lmax), lmax * 0.999):
        r = BranchAndBound(ev, **bnb_kwargs).run(certify=L)
        got = {tuple(e['active']): e['bound'] for e in r['leaves_above']}
        need = {d for d, (_, l) in data.items() if l > L}
        d_ok = need <= set(got)
        e_ok = all(bd > L for bd in got.values())
        f_ok = abs(r['certified_upper_bound'] - max([L] + list(got.values()))) <= REL * L
        report(f"level {L:.6f}", r['complete'] and d_ok and e_ok and f_ok,
               f"listed {len(got)} (designs achieving > L: {len(need)}, with leaf bound > L: "
               f"{sum(bd > L for bd, _ in data.values())}); UB {r['certified_upper_bound']:.6f}; "
               f"D {d_ok} E {e_ok} F {f_ok}; nodes {r['stats']['nodes']}, {r['elapsed_sec']:.0f}s")

    r = BranchAndBound(ev, **bnb_kwargs).run(certify='max', certify_start=1.5 * bmax)
    report("start above max", r['certified_upper_bound'] == 1.5 * bmax and not r['leaves_above'],
           f"UB {r['certified_upper_bound']:.6f}, listed {len(r['leaves_above'])}, "
           f"nodes {r['stats']['nodes']}")
    return ok_all


def main():
    ok = True
    tc = TypedCandidates(build_system(ARBITRARY_START_THETAS_DEG))
    ev = mtv.make_evaluator(tc)
    ok &= check("two-panel mixed, 3 sites", ev, list(tc.enumerate_designs(ev.target_rank)),
                dict(rows=tc.rows, site_of=tc.site_of, seed=0, verbose=False,
                     bound_margin=MARGIN))
    tc = TypedCandidates(build_six_site_system(), base_thetas_deg=TP6_THETAS)
    ev = mtv.make_evaluator(tc)
    ok &= check("two-panel mixed, 6 sites", ev, list(tc.enumerate_designs(ev.target_rank)),
                dict(rows=tc.rows, site_of=tc.site_of, seed=0, verbose=False,
                     bound_margin=MARGIN))
    if 'birdsfoot' in sys.argv[1:]:
        system = build_birdsfoot_system(np.array(BIRDSFOOT_START_THETAS_DEG))
        ev = SetEvaluator(system, system.total_dofs - 6, BIRDSFOOT_START_THETAS_DEG, seed=0)
        ok &= check("birds-foot all-V, 9 of 12", ev, list(combinations(range(ev.m), 9)),
                    dict(k=9, seed=0, verbose=False, bound_margin=MARGIN))
    print("OVERALL:", "PASS" if ok else "FAIL")
    return ok


if __name__ == "__main__":
    sys.exit(0 if main() else 1)

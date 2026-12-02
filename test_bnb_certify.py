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
  and checks H-L of the 2026-12-02 fixes (leaf padding, leaf SDP
  failures, anytime bound, checkpoint/resume): see check_fixes.

Systems: two-panel mixed 3 sites (10 designs) and 6 sites (336) by
default; `birdsfoot` adds birds-foot all-V, 9 of 12 (220 designs; the
achieved values take ~1 h on the laptop).

Run: python -u test_bnb_certify.py [birdsfoot]
"""
import sys, os, time, copy, tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from coupling_types import TypedCandidates
from two_panel_six_sites import build_six_site_system, START_THETAS_DEG as TP6_THETAS
from interactive_optimizer import (build_system, ARBITRARY_START_THETAS_DEG,
                                   build_birdsfoot_system, BIRDSFOOT_START_THETAS_DEG)
from itertools import combinations
import mixed_types_validation as mtv
from swap_search import SetEvaluator
from branch_and_bound import BranchAndBound, padded_leaf_bound

MARGIN = 3e-4
REL = 1e-9          # float slack in comparisons


def exhaustive(ev, designs):
    """{design: (padded leaf bound, achieved lambda_min)} for bounded designs
    (padded exactly as B&B pads leaves: margin, plus 1% if inaccurate)."""
    out = {}
    for d in designs:
        d = tuple(sorted(int(i) for i in d))
        s, b, _, _ = padded_leaf_bound(ev, d, MARGIN)
        if s != 'bounded':
            continue
        r = ev.evaluate(d)
        out[d] = (b, r['lambda_min'] if r['feasible'] else 0.0)
    return out


def tampered(ev, status_of=None, fail=()):
    """Shallow copy of a SetEvaluator whose cached bound results are edited:
    status_of(key) -> solver_status to report for each cached key; fail =
    keys whose bound SDP is made to 'fail' (status 'unresolved' with its
    reference kept, i.e. what bound_node returns when the solve raises).
    The original evaluator is untouched."""
    ev2 = copy.copy(ev)
    ev2._bound_cache = dict(ev._bound_cache)
    ev2._bound_info = {k: dict(v) for k, v in ev._bound_info.items()}
    if status_of is not None:
        for k, info in ev2._bound_info.items():
            info['solver_status'] = status_of(k)
    for k in fail:
        _, _, ref = ev2._bound_cache[k]
        ev2._bound_cache[k] = ('unresolved', None, ref)
        ev2._bound_info[k] = dict(solver_status=None, reason='test-injected SDP failure')
    return ev2


def check_fixes(name, ev, data, bnb_kwargs, tmpdir):
    """The three 2026-12-02 fixes (sec 7.20):

      H  relaxed-tolerance leaf solves are padded 1% like nodes: with every
         cached leaf marked 'optimal_inaccurate', each listed bound is the
         margined bound * 1.01, leaves_relaxed > 0, and the certificate
         stays valid (>= every achieved value).
      I  a leaf whose SDP fails is listed in leaf_sdp_errors with a finite
         fallback (its carried bound), and the certificate stays finite
         and valid (the failure is injected at the leaf that first sets
         the threshold, so it is surely reached).
      J  anytime: stopped after N nodes, the certificate is finite and
         >= every design's achieved value, for several N.
      K  checkpoint / resume: stopped after N nodes, then resumed, gives
         exactly the uninterrupted result (UB, list, node count), in
         'max' and fixed-level mode; a finished checkpoint resumes as done.
      L  resuming a checkpoint with a different search raises ValueError.
    """
    ok_all = True
    lmax = max(l for _, l in data.values())

    def report(label, ok, extra):
        nonlocal ok_all
        ok_all &= bool(ok)
        print(f"  {label}: {extra} -> {'PASS' if ok else 'FAIL'}", flush=True)

    def valid(ub):
        return np.isfinite(ub) and all(l <= ub * (1 + REL) for _, l in data.values())

    # H: padding
    ev_h = tampered(ev, status_of=lambda k: 'optimal_inaccurate')
    data_h = {d: padded_leaf_bound(ev_h, d, MARGIN)[1] for d in data}
    r = BranchAndBound(ev_h, **bnb_kwargs).run(certify='max')
    raw = lambda d: ev.bound(d)[1] * (1 + MARGIN)       # margined, unpadded
    pads = [abs(e['bound'] - raw(tuple(e['active'])) * 1.01) <= REL * e['bound']
            and abs(e['bound'] - data_h[tuple(e['active'])]) <= REL * e['bound']
            for e in r['leaves_above']]
    h = (r['complete'] and r['stats']['leaves_relaxed'] > 0 and pads and all(pads)
         and valid(r['certified_upper_bound'])
         and r['certified_upper_bound'] <= max(data_h.values()) * (1 + REL))
    report("H inaccurate leaves padded", h,
           f"UB {r['certified_upper_bound']:.6f}, leaves relaxed {r['stats']['leaves_relaxed']}, "
           f"listed {len(pads)} all padded {all(pads) if pads else None}")

    # I: leaf SDP failure
    r0 = BranchAndBound(ev, **bnb_kwargs).run(certify='max')
    first = tuple(r0['threshold_trace'][0]['active'])
    ev_i = tampered(ev, fail=[first])
    r = BranchAndBound(ev_i, **bnb_kwargs).run(certify='max')
    errs = r['leaf_sdp_errors']
    i_ok = (r['complete'] and r['stats']['leaves_sdp_errors'] >= 1
            and any(tuple(e['active']) == first and np.isfinite(e['fallback_bound'])
                    for e in errs)
            and all(tuple(e['active']) != first for e in r['leaves_above'])
            and valid(r['certified_upper_bound'])
            and r['certified_upper_bound'] >= max(e['fallback_bound'] for e in errs))
    report("I leaf SDP failure", i_ok,
           f"failed {list(first)}: fallback "
           f"{errs[0]['fallback_bound'] if errs else float('nan'):.6f}, UB "
           f"{r['certified_upper_bound']:.6f} (clean run {r0['certified_upper_bound']:.6f})")

    # J: anytime bound
    n_full = r0['stats']['nodes']
    caps = sorted({1, 2, 5, max(1, n_full // 10), max(1, n_full // 2), max(1, n_full - 1)})
    rows = []
    j_ok = True
    for n in caps:
        r = BranchAndBound(ev, **bnb_kwargs).run(certify='max', max_nodes=n)
        good = (not r['complete']) and valid(r['certified_upper_bound'])
        j_ok &= good
        rows.append(f"{n}:{r['certified_upper_bound']:.5f}{'' if good else '!'}")
    report("J anytime bound", j_ok,
           f"best achieved {lmax:.6f}; nodes:UB {' '.join(rows)}")

    # K: checkpoint / resume
    k_ok, notes = True, []
    lvals = sorted(l for _, l in data.values())
    for mode in ('max', 0.5 * (lvals[len(lvals) // 2] + lmax)):
        full = BranchAndBound(ev, **bnb_kwargs).run(certify=mode)
        path = os.path.join(tmpdir, f'ck_{mode}.json')
        cut = max(1, full['stats']['nodes'] // 3)
        part = BranchAndBound(ev, **bnb_kwargs).run(certify=mode, max_nodes=cut,
                                                    checkpoint_path=path)
        res = BranchAndBound(ev, **bnb_kwargs).run(certify=mode, checkpoint_path=path,
                                                   resume=True)
        again = BranchAndBound(ev, **bnb_kwargs).run(certify=mode, checkpoint_path=path,
                                                     resume=True)
        same = (res['complete'] and not part['complete']
                and res['certified_upper_bound'] == full['certified_upper_bound']
                and res['leaves_above'] == full['leaves_above']
                and res['stats'] == full['stats']
                and again['complete'] and again['stats'] == full['stats']
                and again['certified_upper_bound'] == full['certified_upper_bound'])
        k_ok &= same
        notes.append(f"{mode if mode == 'max' else format(mode, '.6f')}: stop at {cut} of "
                     f"{full['stats']['nodes']} nodes, UB {res['certified_upper_bound']:.6f} vs "
                     f"{full['certified_upper_bound']:.6f}")
    report("K checkpoint/resume", k_ok, "; ".join(notes))

    # L: mismatched checkpoint
    path = os.path.join(tmpdir, 'ck_max.json')
    try:
        BranchAndBound(ev, **{**bnb_kwargs, 'bound_margin': 2 * MARGIN}).run(
            certify='max', checkpoint_path=path, resume=True)
        l_ok = False
    except ValueError:
        l_ok = True
    report("L mismatched checkpoint refused", l_ok, "different bound_margin")
    return ok_all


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
    with tempfile.TemporaryDirectory() as tmpdir:
        ok_all &= check_fixes(name, ev, data, bnb_kwargs, tmpdir)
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

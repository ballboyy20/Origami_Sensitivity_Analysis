"""
flasher_bound_sample.py

How long would a COMPLETE all-V flasher B&B take? A floor from a random
sample of leaf bounds (KINEMATIC_COUPLING_SUMMARY.md sec 7.20).

Argument: B&B can prune a node only if its bound is <= incumbent * (1 +
prune_rel_tol), and a node's relaxation contains every leaf below it, so
its bound is >= each leaf's own bound (up to reference-angle and solver
differences, which is why this is a floor "in practice", not a theorem).
So every full-rank leaf whose margined bound beats the incumbent is
reached and evaluated, whatever the branching order. Counting those
leaves gives a floor on the run's evaluations, and hence its time.

The script draws --n uniform random 15-of-24 orbit sets (no repeats),
computes each one's leaf bound exactly as B&B does (SetEvaluator.bound,
MOSEK, per-set seed 31 as in flasher_bnb.py; 'infeasible' = no full-rank
reference; 'sdp_failed' = reference found but the SDP failed, counted as
unprunable, as B&B can't prune it either), multiplies by the B&B margin (1 + 3e-4) and compares it with
incumbent * (1 + 1e-4) for a range of incumbent levels. For each level:

  p      share of full-rank sets that can't be pruned (Wilson 95% CI)
  N      p * (full-rank share) * C(24, 15) leaves that must be evaluated
  floor  N * --sec-per-leaf (default 104 s: the 2026-11-24 all-V run's
         70,504 s over 677 evaluated leaves, node work included)

and the incumbent needed to bring the floor under 1, 2 and 7 days. Bound
solves for sets that turn out prunable are not counted, nor internal
nodes beyond the 104 s average, so the real run is longer.

Mixed types: not sampled. 1.1e13 typed designs; no floor is needed to
see a complete run is out of reach.

Options: --n N (default 1000; ~1.4 s per bound with 7 MOSEK threads, so
~25-40 min), --threads T (default 7), --seed S (sampling seed, default 0),
--incumbent L (reference level, default 8.571e-4, the 2026-11-25 all-V
best), --sec-per-leaf S (default 104), --max-minutes M (stop sampling
early; the report covers what was sampled).

Saves results/flasher_bound_sample_{summary.txt,results.json} (rewritten
every 50 sets, so an interrupted run still leaves usable output) and a
UTF-8 log results/flasher_bound_sample.log.

Run: python -u flasher_bound_sample.py [options]
"""
import sys, os, json, time, argparse
from math import comb, sqrt

import numpy as np
import cvxpy as cp

sys.path.insert(0, os.path.dirname(__file__))
from full_flasher_system import build_flasher_system, START_THETAS_DEG, N_SITES
from swap_search import SetEvaluator
from sdp_theta_optimizer import set_default_solver
from screen_validation import Tee
from flasher_bnb import check_mosek, SEED, MARGIN, K_ALLV, RESULTS_DIR

PRUNE_REL_TOL = 1e-4          # BranchAndBound default, used by flasher_bnb.py
DAY = 86400.0


def wilson(k, n, z=1.96):
    """Wilson 95% interval for a binomial share k/n."""
    if n == 0:
        return 0.0, 1.0
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, c - h), min(1.0, c + h)


def report(samples, args, elapsed):
    n_total = comb(N_SITES, K_ALLV)
    n = len(samples)
    bounded = [s for s in samples if s['status'] == 'bounded']
    unresolved = [s for s in samples if s['status'] not in ('bounded', 'infeasible')]
    n_inf = n - len(bounded) - len(unresolved)
    # an unresolved leaf (SDP failed with a reference) can't be pruned by
    # B&B either, so it counts as full rank and unprunable
    n_full = len(bounded) + len(unresolved)
    f_full = n_full / n if n else 0.0
    b = np.array([s['bound'] * (1 + MARGIN) for s in bounded])

    L = [f"All-V flasher leaf-bound sample: {n} random 15-of-24 sets of "
         f"{n_total:,} ({elapsed / 60:.0f} min); MOSEK ({args.threads} threads), "
         f"bound margin {MARGIN:.0e}, prune tol {PRUNE_REL_TOL:.0e}, "
         f"{args.sec_per_leaf:g} s per evaluated leaf",
         "=" * 78,
         f"full rank {n_full} ({f_full:.1%}; {n_inf} infeasible, {len(unresolved)} "
         f"SDP failures counted as unprunable) -> ~{f_full * n_total:,.0f} full-rank sets"]
    if n_full == 0:
        return L, {}
    L.append("leaf bound quantiles (x1e-4, margined): "
             + "  ".join(f"{q:.0%} {v * 1e4:.2f}" for q, v in
                         zip([0, .1, .25, .5, .75, .9, 1],
                             np.quantile(b, [0, .1, .25, .5, .75, .9, 1]))))
    L.append("")
    L.append(f"{'incumbent':>10}  {'p (unprunable)':>22}  {'leaves to evaluate':>26}  "
             f"{'floor (days)':>22}")

    def row(lev):
        k = int((b > lev * (1 + PRUNE_REL_TOL)).sum()) + len(unresolved)
        p, (lo, hi) = k / n_full, wilson(k, n_full)
        N = [x * f_full * n_total for x in (p, lo, hi)]
        d = [x * args.sec_per_leaf / DAY for x in N]
        return dict(incumbent=lev, k=k, p=p, p_lo=lo, p_hi=hi, leaves=N[0],
                    leaves_lo=N[1], leaves_hi=N[2], days=d[0], days_lo=d[1], days_hi=d[2])

    levels = sorted(set(np.round(np.arange(6.5e-4, 1.3e-3 + 1e-12, 0.5e-4), 8).tolist()
                        + [args.incumbent]))
    rows = [row(lev) for lev in levels]
    for r in rows:
        mark = "  <- reference" if r['incumbent'] == args.incumbent else ""
        L.append(f"{r['incumbent']:10.3e}  {r['p']:7.2%} [{r['p_lo']:6.2%}, {r['p_hi']:6.2%}]  "
                 f"{r['leaves']:9,.0f} [{r['leaves_lo']:7,.0f}, {r['leaves_hi']:7,.0f}]  "
                 f"{r['days']:7.1f} [{r['days_lo']:6.1f}, {r['days_hi']:6.1f}]{mark}")

    # incumbent needed for the floor to fit a budget: scan sorted bounds
    L.append("")
    need = {}
    for days in (1, 2, 7):
        max_leaves = days * DAY / args.sec_per_leaf
        # largest k allowed among the sample, then the level that achieves it
        k_max = max_leaves / (f_full * n_total) * n_full - len(unresolved)
        bs = np.sort(b)[::-1]
        if k_max < 0:
            lev = float('inf')
        elif k_max >= len(bs):
            lev = 0.0
        else:
            lev = float(bs[int(k_max)]) / (1 + PRUNE_REL_TOL)
        need[days] = lev
        head = f"floor under {days} day{'s' if days > 1 else ''}: "
        if not np.isfinite(lev):
            L.append(head + f"not reachable by raising the incumbent (the "
                     f"{len(unresolved)} SDP-failed sample sets alone exceed it)")
        elif lev == 0.0:
            L.append(head + "any incumbent")
        else:
            L.append(head + f"needs an incumbent of ~{lev:.3e} "
                     f"({lev / args.incumbent - 1:+.1%} vs. reference)")
    L.append("(point estimates; the floor ignores prunable leaves' bound solves and "
             "extra node work, so the real run is longer)")
    return L, dict(n_full=n_full, f_full=f_full, n_infeasible=n_inf,
                   n_unresolved=len(unresolved), table=rows, incumbent_needed=need)


def save(samples, args, elapsed, done):
    L, est = report(samples, args, elapsed)
    if not done:
        L.insert(1, "(PARTIAL: sampling still running or stopped early)")
    base = os.path.join(RESULTS_DIR, 'flasher_bound_sample')
    with open(base + '_summary.txt', 'w', encoding='utf-8') as f:
        f.write("\n".join(L) + "\n")
    with open(base + '_results.json', 'w', encoding='utf-8') as f:
        json.dump(dict(args=vars(args), done=done, elapsed_sec=elapsed,
                       n_total=comb(N_SITES, K_ALLV), estimate=est, samples=samples),
                  f, indent=1)
    return L


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=1000)
    ap.add_argument('--threads', type=int, default=7)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--incumbent', type=float, default=8.571e-4)
    ap.add_argument('--sec-per-leaf', type=float, default=104.0)
    ap.add_argument('--max-minutes', type=float, default=None)
    args = ap.parse_args()

    os.makedirs(RESULTS_DIR, exist_ok=True)
    sys.stdout = Tee(os.path.join(RESULTS_DIR, 'flasher_bound_sample.log'))
    check_mosek(args.threads)
    set_default_solver(cp.MOSEK, mosek_params={'MSK_IPAR_NUM_THREADS': args.threads})

    system = build_flasher_system()
    ev = SetEvaluator(system, system.total_dofs - 6, START_THETAS_DEG, seed=SEED)
    rng = np.random.default_rng(args.seed)
    seen, samples = set(), []
    t0 = time.perf_counter()
    while len(samples) < args.n:
        if args.max_minutes is not None and time.perf_counter() - t0 > 60 * args.max_minutes:
            print(f"stopping at --max-minutes {args.max_minutes}", flush=True)
            break
        key = tuple(sorted(rng.choice(N_SITES, K_ALLV, replace=False).tolist()))
        if key in seen:
            continue
        seen.add(key)
        ts = time.perf_counter()
        # same classification as BranchAndBound's leaves: 'unresolved' with
        # no reference = rank deficient (infeasible); with a reference = the
        # SDP failed (can't prune)
        try:
            status, bound, ref = ev.bound(key)
            if status == 'unresolved':
                status = 'infeasible' if ref is None else 'sdp_failed'
        except (RuntimeError, ValueError) as e:
            status, bound = f'sdp_failed: {e}'[:200], None
        samples.append(dict(active=list(key), status=status, bound=bound,
                            sec=time.perf_counter() - ts))
        if len(samples) % 50 == 0:
            el = time.perf_counter() - t0
            L = save(samples, args, el, done=False)
            line = next((l for l in L if '<- reference' in l), '')
            print(f"[{el:6.0f}s] {len(samples)} sets; at {args.incumbent:.3e}: "
                  f"{line.split('  ', 1)[-1].strip() if line else 'no full-rank sets yet'}",
                  flush=True)
    L = save(samples, args, time.perf_counter() - t0, done=len(samples) >= args.n)
    print("\n" + "\n".join(L), flush=True)
    print(f"Saved: {os.path.join(RESULTS_DIR, 'flasher_bound_sample')}_summary.txt / "
          f"_results.json")


if __name__ == "__main__":
    main()

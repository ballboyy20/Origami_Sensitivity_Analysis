"""
flasher_bnb.py

Coupling selection on the whole flasher (full_flasher_system.py: hub + 5
gores, 26 bodies, target rank 150), cyclically symmetric designs with tied
angles. Parts (argv[1]; each saves its own files, so both can run at once):

  allv    All V-grooves: choose 15 of the 24 orbits (150 rows), 1.3M sets.
          Incumbent: one-swap search from a random full-rank set, then B&B
          (screen f = 0.8, bound margin 3e-4), capped at --max-hours.
  mixed   Flat / V-groove / socket per site (72 candidates), exactly 150
          rows (30 per gore). Incumbent: the same all-V swap result (each
          part recomputes it; deterministic) or --incumbent, lifted to typed
          candidates,
          then B&B with the same settings. Likely stops at the cap; the
          incumbent trace records how good it got.
  swap    All-V swap search only, no B&B: from --incumbent if given (e.g.
          the 2026-11-25 best 0,3,5,6,7,8,10,11,12,14,17,19,21,22,23),
          else from the same random start as allv. Up to --swap-passes
          passes.

Every SDP uses MOSEK (sdp_theta_optimizer.set_default_solver): on this
system Clarabel fails and its SCS fallback is ~15 min per solve and badly
wrong (flasher_timing.py, 2026-11-18). The run aborts at start if MOSEK
can't solve a test problem (e.g. no license), since without bounds B&B
can't prune anything.

Options: --max-hours H (default 13), --threads N (MOSEK threads, default 7;
set OMP/OPENBLAS/MKL_NUM_THREADS to match), --frac F (screen, default 0.8),
--swap-passes P (default 10; 0 = skip swap, start from the random set),
--incumbent I (comma-separated all-V orbit indices, e.g. the 2026-11-19
swap result 1,4,5,6,8,9,10,11,12,13,15,18,20,22,23; skips the random start
and swap search, ~2 h; the set is evaluated once and B&B reuses it),
--screen-recheck R (screened leaves re-evaluated in full after the search,
default 5; each costs a full ~140 s evaluation, and the default of 20
took ~50 min with no gain in the sec 7.19 replay; 0 = no recheck).

Swap options (all swap searches; sec 7.20: best-of-5 values of one set
spread ~+-5% here, so a 1e-4 acceptance test would chase noise):
--swap-tol T (relative improvement to accept a swap, default 0.02),
--confirm-restarts N (extra restarts on the current design and on a
winning swap before it is accepted, compared best-of-(5+N) vs the same;
default 10, ~14 min per confirmation; 0 = off, the old behaviour),
--two-swap (when no 1-swap improves, search all 3,780 2-swaps before
stopping; ~1.5 h of bound solves per neighbourhood plus evaluations, with
no one-restart screen yet -- use for the swap part only).
With --incumbent, allv/mixed still skip the swap search (as before).

  certify  All-V bound-only certificate search (BranchAndBound.run
           (certify=...), sec 7.20): no leaf is evaluated, so no design
           is found; the result is a certified upper bound on every
           all-V design's lambda_min, capped at --max-hours. Default:
           threshold rises to the largest leaf bound (certify_start
           --certify-start, default 0). --level L instead fixes the
           threshold at L and lists every design whose bound exceeds it
           (empty list = certified <= L). The gap is reported against
           --ref-lambda (default 8.571e-4, the 2026-11-25 all-V best).
           The bound is valid even if the cap stops the search (open
           nodes carry their ancestors' bounds). State is checkpointed
           every --checkpoint-min minutes (default 10) to
           results/flasher_bnb_<tag>_checkpoint.json; rerun the same
           command with --resume to continue after a cap or a crash (the
           log is appended). A fresh run refuses to overwrite a checkpoint.

Saves: results/flasher_bnb_<part>_{summary.txt,results.json} and a UTF-8
progress log results/flasher_bnb_<part>.log.

Run: python -u flasher_bnb.py <allv|mixed> [options]
"""
import sys, os, json, time, argparse
import numpy as np
import cvxpy as cp

sys.path.insert(0, os.path.dirname(__file__))
from full_flasher_system import (build_flasher_system, START_THETAS_DEG, N_SITES,
                                 describe_counts, CREASE_NAMES)
from coupling_types import TypedCandidates
from swap_search import SetEvaluator, swap_search
from branch_and_bound import BranchAndBound, _rank_full
from sdp_theta_optimizer import set_default_solver
from screen_validation import Tee, bnb_line

RESULTS_DIR = os.path.join(os.path.dirname(__file__), 'results')
SEED = 31
MARGIN = 3e-4
K_ALLV = 15


def check_mosek(threads):
    x = cp.Variable((2, 2), symmetric=True)
    p = cp.Problem(cp.Maximize(cp.trace(x)), [x << np.eye(2)])
    try:
        p.solve(solver=cp.MOSEK, mosek_params={'MSK_IPAR_NUM_THREADS': threads})
    except Exception as e:
        sys.exit(f"MOSEK unavailable ({type(e).__name__}: {e}); aborting -- B&B "
                 f"without working bounds can't prune.")
    if p.status != 'optimal':
        sys.exit(f"MOSEK test solve returned {p.status}; aborting.")


def allv_incumbent(args, log):
    """All-V incumbent: --incumbent if given, else a random full-rank
    15-orbit start; then swap search (always for part 'swap'; for
    allv/mixed only from the random start)."""
    system = build_flasher_system()
    tr = system.total_dofs - 6
    ev = SetEvaluator(system, tr, START_THETAS_DEG, seed=SEED)
    t0 = time.perf_counter()
    if args.incumbent is not None:
        start = args.incumbent
        r0 = ev.evaluate(start)
        if not r0['feasible']:
            sys.exit(f"--incumbent {start} can't reach full rank; aborting.")
        log(f"Given incumbent {start}: lambda_min {r0['lambda_min']:.6e} "
            f"({describe_counts(start)}); {time.perf_counter() - t0:.0f}s")
        if args.part != 'swap':
            return system, ev, start, r0['lambda_min'], None
    else:
        rng = np.random.default_rng(SEED)
        while True:
            start = sorted(rng.choice(N_SITES, K_ALLV, replace=False).tolist())
            if _rank_full(system, set(start), tr, rng.uniform(0, np.pi, N_SITES), 1.0):
                break
        r0 = ev.evaluate(start)
        log(f"Random full-rank start {start}: lambda_min {r0['lambda_min']:.6e} "
            f"({time.perf_counter() - t0:.0f}s)")
    if args.swap_passes <= 0:
        return system, ev, start, r0['lambda_min'], None
    sw = swap_search(ev, start, improve_rel_tol=args.swap_tol, max_passes=args.swap_passes,
                     verbose=True, two_swap=args.two_swap,
                     confirm_restarts=args.confirm_restarts)
    dt = time.perf_counter() - t0
    log(f"Swap search ({'1- and 2-swap' if args.two_swap else '1-swap'}, tol "
        f"{args.swap_tol:g}, confirm +{args.confirm_restarts} restarts): {sw['active']} "
        f"lambda_min {sw['lambda_min']:.6e} ({describe_counts(sw['active'])}); "
        f"{'converged' if sw['converged'] else 'pass cap reached'}; {dt:.0f}s, "
        f"{ev.n_bound_calls} bound solves, {ev.n_eval_calls} evaluations, "
        f"{ev.n_confirm_calls} confirmations")
    if args.confirm_restarts > 0:
        log(f"   start value confirmed: {sw['start_lambda_min']:.6e} "
            f"(best of {ev.n_restarts + args.confirm_restarts} restarts)")
    for i, p in enumerate(sw['passes'], 1):
        a = p['accepted']
        log(f"   pass {i}: " + (f"{a['kind']} {a['out']} -> {a['into']}, "
                                f"{a['lambda_before']:.6e} -> {a['lambda_after']:.6e}"
                                if a else "no improving swap"))
    return system, ev, sw['active'], sw['lambda_min'], sw


def run_bnb(bnb, inc, args):
    return bnb.run(incumbent_active=inc, max_nodes=10 ** 9,
                   max_sec=args.max_hours * 3600, log_every=25)


def summarize(L, r, describe):
    L += bnb_line("B&B", r)
    s = r['stats']
    L.append(f"      pruned bound/rank/cut/cardinality {s['pruned_bound']}/{s['pruned_rank']}/"
             f"{s['pruned_cut']}/{s['pruned_cardinality']}; leaves {s['leaves']} "
             f"(pruned by bound {s['leaves_pruned_bound']}, infeasible "
             f"{s['leaves_infeasible']}, evaluated {s['leaves_evaluated']}); SDP errors: "
             f"nodes {s['sdp_errors']}, leaves {s['leaves_sdp_errors']}; node bounds at "
             f"relaxed tolerance {s['sdp_relaxed']}")
    if r['active'] is not None:
        L.append(f"   best design: {describe(r['active'])}")
    L.append("   incumbent history:")
    for u in r['incumbent_trace']:
        L.append(f"      {u['lambda_min']:.6e} {describe(u['active'])}, node {u['node']}, "
                 f"{u['elapsed_sec']:.0f}s")


def save(part, L, results):
    summary = "\n".join(L)
    print("\n" + summary, flush=True)
    base = os.path.join(RESULTS_DIR, f'flasher_bnb_{part}')
    with open(base + '_summary.txt', 'w', encoding='utf-8') as f:
        f.write(summary + "\n")
    with open(base + '_results.json', 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=1, default=lambda o: o.tolist()
                  if isinstance(o, np.ndarray) else (o if isinstance(o, str) else float(o)))
    print(f"Saved: {base}_summary.txt / _results.json")


def certify_tag(args):
    return 'certify' if args.level is None else f"certify_level_{args.level:.3e}"


def run_certify(args, L, log):
    """Bound-only certificate search over all-V designs (no evaluations).
    Checkpoints every --checkpoint-min minutes to
    results/flasher_bnb_<tag>_checkpoint.json; --resume continues from it."""
    system = build_flasher_system()
    ev = SetEvaluator(system, system.total_dofs - 6, START_THETAS_DEG, seed=SEED)
    mode = 'max' if args.level is None else args.level
    ck_path = os.path.join(RESULTS_DIR, f'flasher_bnb_{certify_tag(args)}_checkpoint.json')
    if args.resume and not os.path.exists(ck_path):
        sys.exit(f"--resume: no checkpoint at {ck_path}")
    if not args.resume and os.path.exists(ck_path):
        sys.exit(f"A checkpoint already exists at {ck_path}: pass --resume to continue "
                 f"it, or move it away to start over.")
    log(f"Certificate search: {'threshold rises from ' + format(args.certify_start, '.3e') if mode == 'max' else 'fixed level ' + format(mode, '.3e')}; "
        f"reference design value {args.ref_lambda:.4e}; checkpoint {ck_path} every "
        f"{args.checkpoint_min:g} min" + (" (RESUMING)" if args.resume else ""))
    bnb = BranchAndBound(ev, k=K_ALLV, seed=SEED, verbose=True, bound_margin=MARGIN)
    r = bnb.run(certify=mode, certify_start=args.certify_start, max_nodes=10 ** 9,
                max_sec=args.max_hours * 3600, log_every=25, checkpoint_path=ck_path,
                checkpoint_every_sec=60 * args.checkpoint_min, resume=args.resume)
    s, ub = r['stats'], r['certified_upper_bound']
    vs_ref = (lambda v: f" ({v / args.ref_lambda - 1:+.1%} vs. reference)"
              if np.isfinite(v) else "")
    log(f"   {'COMPLETE' if r['complete'] else 'INCOMPLETE (cap reached; resume with --resume)'}"
        f": certified upper bound {ub:.6e}{vs_ref(ub)}; {r['elapsed_sec']:.0f}s this session, "
        f"{r['elapsed_total_sec']:.0f}s total, open {100 * r['open_fraction']:.4g}% of designs")
    if not r['complete']:
        log(f"   (anytime bound: open nodes carry up to {r['open_bound']:.6e}{vs_ref(r['open_bound'])}"
            + (f"; largest leaf bound so far {r['leaves_above'][0]['bound']:.6e}"
               if r['leaves_above'] else "") + ")")
    log(f"   nodes {s['nodes']}; pruned bound/rank/cut {s['pruned_bound']}/{s['pruned_rank']}/"
        f"{s['pruned_cut']}; leaves {s['leaves']} (pruned by bound {s['leaves_pruned_bound']}, "
        f"infeasible {s['leaves_infeasible']}, above threshold {len(r['leaves_above'])}); "
        f"SDP errors: nodes {s['sdp_errors']}, leaves {s['leaves_sdp_errors']}; bounds at "
        f"relaxed tolerance (padded 1%): nodes {s['sdp_relaxed']}, leaves {s['leaves_relaxed']}")
    if r['leaf_sdp_errors']:
        log(f"   leaves whose bound SDP failed (covered by their carried bound; re-solve to "
            f"tighten):")
        for e in r['leaf_sdp_errors']:
            log(f"      fallback {e['fallback_bound']:.6e} {e['active']}: {e['reason']}")
    log(f"   leaves above the threshold (top 20 of {len(r['leaves_above'])}):")
    for e in r['leaves_above'][:20]:
        log(f"      {e['bound']:.6e} {e['active']} ({describe_counts(e['active'])})")
    save(certify_tag(args), L, dict(part='certify', level=args.level,
                                    certify_start=args.certify_start,
                                    ref_lambda=args.ref_lambda, bnb=r))


def parse_incumbent(s):
    try:
        inc = sorted({int(x) for x in s.replace(' ', '').split(',') if x})
    except ValueError:
        raise argparse.ArgumentTypeError(f"not a comma-separated list of ints: {s!r}")
    if len(inc) != K_ALLV or not all(0 <= i < N_SITES for i in inc):
        raise argparse.ArgumentTypeError(
            f"need {K_ALLV} distinct orbit indices in [0, {N_SITES - 1}], got {inc}")
    return inc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('part', choices=['allv', 'mixed', 'swap', 'certify'])
    ap.add_argument('--max-hours', type=float, default=13.0)
    ap.add_argument('--threads', type=int, default=7)
    ap.add_argument('--frac', type=float, default=0.8)
    ap.add_argument('--swap-passes', type=int, default=10)
    ap.add_argument('--incumbent', type=parse_incumbent, default=None)
    ap.add_argument('--screen-recheck', type=int, default=5)
    ap.add_argument('--swap-tol', type=float, default=0.02)
    ap.add_argument('--confirm-restarts', type=int, default=10)
    ap.add_argument('--two-swap', action='store_true')
    ap.add_argument('--level', type=float, default=None)
    ap.add_argument('--certify-start', type=float, default=0.0)
    ap.add_argument('--ref-lambda', type=float, default=8.571e-4)
    ap.add_argument('--resume', action='store_true')
    ap.add_argument('--checkpoint-min', type=float, default=10.0)
    args = ap.parse_args()
    if args.resume and args.part != 'certify':
        ap.error("--resume is only supported for part 'certify'")

    os.makedirs(RESULTS_DIR, exist_ok=True)
    log_name = certify_tag(args) if args.part == 'certify' else args.part
    sys.stdout = Tee(os.path.join(RESULTS_DIR, f'flasher_bnb_{log_name}.log'),
                     mode='a' if args.resume else 'w')
    check_mosek(args.threads)
    set_default_solver(cp.MOSEK, mosek_params={'MSK_IPAR_NUM_THREADS': args.threads})

    L = [f"Full flasher B&B, part '{args.part}': hub + 5 gores, 26 bodies, target rank 150, "
         f"24 orbit sites (cyclic, tied angles); MOSEK ({args.threads} threads), bound margin "
         + (f"{MARGIN:.0e}, cap {args.max_hours} h" if args.part == 'certify' else
            f"{MARGIN:.0e}, screen f = {args.frac}, screen recheck {args.screen_recheck}, "
            f"cap {args.max_hours} h; swap tol {args.swap_tol:g}, confirm restarts "
            f"{args.confirm_restarts}, two-swap {args.two_swap}"),
         f"Creases per gore (3 sites each, site = 3 * crease + j): {', '.join(CREASE_NAMES)}",
         "=" * 78]
    print("\n".join(L), flush=True)

    def log(s):
        print(s, flush=True)
        L.append(s)

    if args.part == 'certify':
        run_certify(args, L, log)
        return

    system, ev, inc, inc_lam, sw = allv_incumbent(args, log)
    results = dict(part=args.part, incumbent_given=args.incumbent is not None,
                   screen_recheck=args.screen_recheck, incumbent_start=inc, incumbent_lambda=inc_lam,
                   swap_tol=args.swap_tol, confirm_restarts=args.confirm_restarts,
                   two_swap=args.two_swap,
                   swap=None if sw is None else {k: v for k, v in sw.items()
                                                 if k in ('active', 'lambda_min', 'theta',
                                                          'start_active',
                                                          'start_lambda_min', 'passes',
                                                          'converged', 'n_two_swap_searches',
                                                          'n_two_swap_escapes',
                                                          'n_sets_evaluated', 'n_sets_bounded',
                                                          'elapsed_sec')})

    if args.part == 'swap':
        save(args.part, L, results)
        return
    if args.part == 'allv':
        bnb = BranchAndBound(ev, k=K_ALLV, seed=SEED, verbose=True, screen_frac=args.frac,
                             screen_recheck=args.screen_recheck, bound_margin=MARGIN)
        r = run_bnb(bnb, inc, args)
        summarize(L, r, lambda a: f"{a} ({describe_counts(a)})")
    else:
        tc = TypedCandidates(system)
        tr = system.total_dofs - 6
        evm = SetEvaluator(tc.system, tr, tc.base_thetas_deg, seed=SEED,
                           rows=tc.rows, sites=tc.site_of)
        inc_m = tc.from_site_kinds({s: 'vgroove' for s in inc})
        log(f"Mixed: {tc.m} candidates; incumbent (all-V, lifted) "
            f"{tc.describe(inc_m, 3)}")
        bnb = BranchAndBound(evm, rows=tc.rows, site_of=tc.site_of, seed=SEED, verbose=True,
                             screen_frac=args.frac, screen_recheck=args.screen_recheck,
                             bound_margin=MARGIN)
        r = run_bnb(bnb, inc_m, args)
        summarize(L, r, lambda a: tc.describe(a, 3))
        results['incumbent_start_typed'] = inc_m

    results['bnb'] = r
    save(args.part, L, results)


if __name__ == "__main__":
    main()

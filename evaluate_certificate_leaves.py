"""
evaluate_certificate_leaves.py

Achieved lambda_min of the leaves a flasher certificate search listed
(flasher_bnb.py certify; KINEMATIC_COUPLING_SUMMARY.md sec 7.20). The
certificate search only bounds leaves, never evaluates them, so the
leaves that set the certificate have unknown achieved values. This finds
out whether such a leaf is a better design than the current best, or
whether its bound is just loose.

Each set gets the SetEvaluator best-of-5 evaluation (same seed and start
angles as flasher_bnb.py, so the same value B&B would have computed),
then --extra-restarts more (SetEvaluator.confirm). Default 15, i.e. best
of 20, the same budget as the reference best 8.571e-4 (sec 7.20: one
best-of-5 is only good to ~+-5% on the flasher). Each restart is ~83 s
here, so ~28 min per set at the default.

Sets: the top --top leaves (by bound) of --results (default
results/flasher_bnb_certify_results.json), and/or --sets "a,b,...;c,d,...".
--compare-reference also evaluates the reference design
0,3,5,6,7,8,10,11,12,14,17,19,21,22,23 with the same budget, for a
like-for-like comparison.

Needs MOSEK (the bound SDP is part of every evaluation on the flasher).
Options: --threads N (MOSEK threads, default 7; set OMP/OPENBLAS/
MKL_NUM_THREADS to match), --ref-lambda (default 8.571e-4).

Saves results/flasher_certificate_leaf_eval_{summary.txt,results.json}
and a UTF-8 log .log.

Run: python -u evaluate_certificate_leaves.py [--top N] [--sets ...]
"""
import sys, os, json, time, argparse
import numpy as np
import cvxpy as cp

sys.path.insert(0, os.path.dirname(__file__))
from full_flasher_system import build_flasher_system, START_THETAS_DEG, N_SITES, describe_counts
from swap_search import SetEvaluator
from branch_and_bound import padded_leaf_bound
from sdp_theta_optimizer import set_default_solver
from screen_validation import Tee
from flasher_bnb import check_mosek, SEED, MARGIN, K_ALLV, RESULTS_DIR

REFERENCE_SET = [0, 3, 5, 6, 7, 8, 10, 11, 12, 14, 17, 19, 21, 22, 23]
OUT = 'flasher_certificate_leaf_eval'


def parse_sets(s):
    sets = []
    for part in s.split(';'):
        part = part.strip()
        if not part:
            continue
        st = sorted({int(x) for x in part.replace(' ', '').split(',') if x})
        if len(st) != K_ALLV or st[0] < 0 or st[-1] >= N_SITES:
            raise argparse.ArgumentTypeError(
                f"each set needs {K_ALLV} distinct orbit indices in 0..{N_SITES - 1}: {part}")
        sets.append(st)
    return sets


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', default=os.path.join(RESULTS_DIR,
                                                       'flasher_bnb_certify_results.json'))
    ap.add_argument('--top', type=int, default=1)
    ap.add_argument('--sets', type=parse_sets, default=None)
    ap.add_argument('--extra-restarts', type=int, default=15)
    ap.add_argument('--compare-reference', action='store_true')
    ap.add_argument('--ref-lambda', type=float, default=8.571e-4)
    ap.add_argument('--threads', type=int, default=7)
    args = ap.parse_args()

    os.makedirs(RESULTS_DIR, exist_ok=True)
    sys.stdout = Tee(os.path.join(RESULTS_DIR, OUT + '.log'))
    check_mosek(args.threads)
    set_default_solver(cp.MOSEK, mosek_params={'MSK_IPAR_NUM_THREADS': args.threads})

    # (set, certificate bound or None, label)
    todo = []
    if args.top > 0:
        with open(args.results, encoding='utf-8') as f:
            cert = json.load(f)
        for e in cert['bnb']['leaves_above'][:args.top]:
            todo.append((sorted(e['active']), e['bound'], 'certificate leaf'))
    for s in args.sets or []:
        todo.append((s, None, 'given'))
    if args.compare_reference:
        todo.append((REFERENCE_SET, None, 'reference'))
    seen, uniq = set(), []
    for s, b, lab in todo:
        if tuple(s) not in seen:
            seen.add(tuple(s))
            uniq.append((s, b, lab))
    if not uniq:
        sys.exit("nothing to evaluate (use --top, --sets or --compare-reference)")

    n_tot = 5 + max(args.extra_restarts, 0)
    L = [f"Flasher certificate-leaf evaluation: {len(uniq)} set(s), best of {n_tot} restarts "
         f"(5 + {args.extra_restarts}); MOSEK ({args.threads} threads), bound margin "
         f"{MARGIN:.0e}, seed {SEED}; reference value {args.ref_lambda:.4e}",
         "=" * 78]
    print("\n".join(L), flush=True)

    def log(s):
        print(s, flush=True)
        L.append(s)

    system = build_flasher_system()
    ev = SetEvaluator(system, system.total_dofs - 6, START_THETAS_DEG, seed=SEED)
    out = []
    for s, cert_b, lab in uniq:
        t0 = time.perf_counter()
        log(f"{lab} {s} ({describe_counts(s)})")
        status, b, _, sstat = padded_leaf_bound(ev, s, MARGIN)
        tb = time.perf_counter() - t0
        rec = dict(active=s, label=lab, certificate_bound=cert_b, bound_status=status,
                   bound=b, bound_solver_status=sstat)
        if status != 'bounded':
            log(f"   bound: {status} ({ev.bound_info(s).get('reason')}); not evaluated")
            out.append(rec)
            continue
        log(f"   bound {b:.6e} ({sstat}, {tb:.0f}s)" +
            (f"; certificate search had {cert_b:.6e}" if cert_b is not None else ""))
        r5 = ev.evaluate(s)
        t5 = time.perf_counter() - t0
        if not r5['feasible']:
            log(f"   best of 5: FAILED ({r5.get('error')}), {t5:.0f}s")
            rec.update(feasible=False, error=r5.get('error'))
            out.append(rec)
            continue
        log(f"   best of 5:  {r5['lambda_min']:.6e} ({r5['lambda_min'] / args.ref_lambda:.1%} "
            f"of reference), {t5:.0f}s")
        rc = ev.confirm(s, args.extra_restarts)
        lam = rc['lambda_min']
        dt = time.perf_counter() - t0
        log(f"   best of {rc.get('n_restarts_total', 5)}: {lam:.6e} ({lam / args.ref_lambda:.1%} of "
            f"reference, {lam / args.ref_lambda - 1:+.1%}); bound / achieved {b / lam:.3f}; "
            f"{dt:.0f}s" + (f"; extra restarts: {rc['confirm_error']}"
                            if rc.get('confirm_error') else ""))
        rec.update(feasible=True, lambda_min_best_of_5=r5['lambda_min'], lambda_min=lam,
                   n_restarts=rc.get('n_restarts_total', 5), theta=rc['theta'],
                   bound_over_achieved=b / lam, vs_reference=lam / args.ref_lambda,
                   confirm_error=rc.get('confirm_error'), elapsed_sec=dt)
        out.append(rec)

    better = [r for r in out if r.get('feasible') and r['label'] != 'reference'
              and r['lambda_min'] > args.ref_lambda]
    log("=" * 78)
    log(f"Better than the reference {args.ref_lambda:.4e}: " +
        (", ".join(f"{r['active']} {r['lambda_min']:.6e} ({r['vs_reference'] - 1:+.1%})"
                   for r in better) if better else "none"))

    summary = "\n".join(L)
    base = os.path.join(RESULTS_DIR, OUT)
    with open(base + '_summary.txt', 'w', encoding='utf-8') as f:
        f.write(summary + "\n")
    with open(base + '_results.json', 'w', encoding='utf-8') as f:
        json.dump(dict(args=dict(results=args.results, top=args.top,
                                 extra_restarts=args.extra_restarts,
                                 ref_lambda=args.ref_lambda, threads=args.threads,
                                 seed=SEED, margin=MARGIN),
                       sets=out), f, indent=1,
                  default=lambda o: o.tolist() if isinstance(o, np.ndarray) else float(o))
    print(f"Saved: {base}_summary.txt / _results.json", flush=True)


if __name__ == "__main__":
    main()

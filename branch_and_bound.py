"""
branch_and_bound.py

Prototype branch-and-bound (B&B) for choosing which candidate couplings to
activate -- Phase 2 of the roadmap (KINEMATIC_COUPLING_SUMMARY.md sec 8.4).
Two modes:

  - V-grooves only: choose k of m candidates (2 rows each).
  - Mixed types (pass `rows` and `site_of`, e.g. from
    coupling_types.TypedCandidates): each site hosts at most one of its
    candidates (flat / V-groove / socket), and the design must have
    exactly target_rank rows. Turning a candidate on turns the rest of its
    site off.

A NODE fixes some couplings on (forced_active), some off (forced_inactive),
and leaves the rest undecided. Search is depth-first from the root. At
each node, in order of cost:

  1. Cardinality: enough rows still available to reach the budget, and not
     too many forced on.
  2. Cut counting (exact constraint, sec 8.3): for every split of the
     panels into two groups, the couplings that could still be active
     must supply >= 6 rows across the split, and the forced-active rows
     inside each group must not exceed 6*(group size - 1) (more would be
     redundant). Likewise the forced-active rows on any one crease (one
     panel pair) must not exceed 6; for a bridge crease this together
     with the >= 6 rule makes its rows exactly 6.
  3. Symmetry: user-supplied panel-geometry symmetries (as permutations of
     coupling indices). Only the lexicographically largest design of each
     symmetric family is kept; a node is discarded as soon as its decided
     couplings make it certain that a symmetric copy wins.
  4. Generic rank: can forced_active + undecided reach full rank? Rank is
     generic in theta (if any theta works, almost every theta does), so a
     few random-theta draws decide this; no "unresolved" status.
  5. Certified bound (sdp_topology_bound): discard if bound <=
     incumbent * (1 + prune_rel_tol).

Surviving nodes branch on the MOST-FRACTIONAL undecided coupling (relaxed z
closest to 0.5), exploring the child that rounds z first (z >= 0.5 -> on).
With branch_rule='symmetry_first', the choice is restricted (when possible)
to the couplings the symmetry test is currently waiting on: for each
symmetry p not yet settled, the first position i where x[i] vs x[p[i]] is
undetermined contributes i and p[i]. Deciding those mirror pairs first lets
test 3 discard mirrored branches near the root instead of near the leaves.

A LEAF is a complete design (k couplings, or exactly the row budget):
certified bound first (via the shared
SetEvaluator), then the full Riemannian evaluation only if the bound beats
the incumbent. The incumbent starts from a supplied design (normally
greedy + swap search) and is updated whenever a leaf beats it.

Certificate: every discarded node's best completion is <= its bound <=
incumbent * (1 + tol), and every evaluated leaf's true optimum is <= its
own bound. So

    certified upper bound = max(incumbent * (1 + tol), max bound over
                                evaluated leaves)

and the certified gap is that minus the incumbent. The incumbent is only
as good as the leaf evaluation (Riemannian is a local method); the gap
quantifies exactly that uncertainty.

ONE-RESTART SCREEN (screen_frac, sec 7.15). A leaf's achieved value never
enters the certificate above -- only its bound does -- so evaluating a
leaf is purely a search for a better incumbent. With screen_frac = f, a
leaf runs one Riemannian restart first and the other n_restarts-1 only if
that restart reaches f * incumbent. The certified upper bound and gap are
therefore exactly what they would be unscreened for the same incumbent
history; the risk is only to search quality (a leaf whose first restart
is poor but whose later restarts would beat the incumbent). To limit
that, after the search the top screen_recheck screened leaves (by
first-restart value) get the full evaluation and may still update the
incumbent. A leaf that passes the screen gets exactly its unscreened
result (see SetEvaluator.evaluate).
"""

import sys, os, time, json
from itertools import combinations

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from sdp_topology_bound import sdp_topology_bound

ROWS_PER_COUPLING = 2      # V-groove-only mode
INACCURATE_PAD = 0.01      # extra relative pad on an 'optimal_inaccurate' SDP bound
CHECKPOINT_VERSION = 1


def padded_leaf_bound(evaluator, leaf, bound_margin):
    """(status, bound, reference, solver_status) for a complete design, with
    the same padding B&B applies to node bounds: bound * (1 + bound_margin),
    then * (1 + INACCURATE_PAD) if the SDP was solved only at relaxed
    tolerances ('optimal_inaccurate', sec 7.19-7.20). bound is None unless
    status is 'bounded'."""
    status, b, ref = evaluator.bound(leaf)
    info = evaluator.bound_info(leaf) if hasattr(evaluator, 'bound_info') else {}
    solver_status = info.get('solver_status')
    if status == 'bounded':
        b = b * (1 + bound_margin)
        if solver_status == 'optimal_inaccurate':
            b *= 1 + INACCURATE_PAD
    return status, b, ref, solver_status


def _json_float(x):
    return None if x is None or not np.isfinite(x) else float(x)


def _float_json(x):
    return float('inf') if x is None else float(x)


def _rank_full(system, active, target_rank, theta, length_scale):
    saved = [(c.active, c.theta) for c in system.couplings]
    try:
        for i, c in enumerate(system.couplings):
            c.active = i in active
            c.set_theta(float(theta[i]))
        C = system.build_constraint_matrix(length_scale=length_scale)
        return C.shape[0] > 0 and np.linalg.matrix_rank(C) >= target_rank
    finally:
        for c, (a, th) in zip(system.couplings, saved):
            c.active = a
            c.set_theta(th)


def reflect(points, planes):
    """Reflect points (n, 3) through each plane in turn; a plane is
    (unit normal, offset c) for the plane {p : p . normal = c}."""
    p = np.array(points, dtype=float)
    for nrm, c in planes:
        nrm = np.asarray(nrm, dtype=float)
        p = p - 2.0 * ((p @ nrm) - c)[:, None] * nrm[None, :]
    return p


def verify_symmetry(evaluator, perm, planes, k, n_sample_sets=300, rel_tol=1e-4,
                    seed=0, designs=None):
    """
    Check that `perm` (perm[i] = image of coupling i) is a genuine symmetry
    before using it to discard branches -- a wrong one would silently
    discard the optimum. Deliberately does NOT compare Riemannian lambda_min
    values: those carry restart noise (sec 7.1: mirror pairs differing by up
    to ~1%), which once caused a valid symmetry to be rejected.

      1. Geometry (exact): reflecting each candidate's contact point through
         `planes` lands on its partner's point, and its face normal is
         parallel (either sign) to the partner's.
      2. Certified bounds (deterministic convex optimum): for every k-set
         (or n_sample_sets random ones, if there are more), the set and its
         image have the same bound to rel_tol and the same feasibility.
         With `designs` (a list of complete designs, e.g. mixed-type ones),
         those are sampled instead of k-sets and `k` is unused.

    Returns (ok, details dict).
    """
    system = evaluator.system
    perm = np.asarray(perm, dtype=int)
    m = len(system.couplings)
    pts = np.array([c.point for c in system.couplings])
    nrm = np.array([c.face_normal for c in system.couplings])
    pts_r = reflect(pts, planes)
    nrm_r = reflect(nrm, [(n, 0.0) for n, _ in planes])   # linear part only
    point_err = float(np.max(np.linalg.norm(pts_r - pts[perm], axis=1)))
    normal_err = float(np.max(1.0 - np.abs(np.sum(nrm_r * nrm[perm], axis=1))))
    geom_ok = point_err < 1e-9 and normal_err < 1e-9

    all_sets = list(designs) if designs is not None else list(combinations(range(m), k))
    rng = np.random.default_rng(seed)
    if len(all_sets) > n_sample_sets:
        idx = rng.choice(len(all_sets), size=n_sample_sets, replace=False)
        sets = [all_sets[i] for i in idx]
    else:
        sets = all_sets
    worst, feas_mismatch = 0.0, 0
    for s in sets:
        img = tuple(sorted(int(perm[i]) for i in s))
        st1, b1, _ = evaluator.bound(s)
        st2, b2, _ = evaluator.bound(img)
        if (st1 == 'bounded') != (st2 == 'bounded'):
            feas_mismatch += 1
        elif st1 == 'bounded':
            worst = max(worst, abs(b1 - b2) / max(abs(b1), 1e-12))
    bound_ok = feas_mismatch == 0 and worst <= rel_tol
    return geom_ok and bound_ok, dict(point_err=point_err, normal_err=normal_err,
                                      n_sets_checked=len(sets),
                                      bound_max_rel_diff=worst,
                                      feasibility_mismatches=feas_mismatch)


class BranchAndBound:
    """
    Parameters
    ----------
    evaluator : swap_search.SetEvaluator
        Shared, cached leaf evaluator (also holds system, registry,
        target_rank, base angles). Sharing it with a prior swap search
        reuses that search's evaluations. In mixed mode it must be built
        with the same rows/sites.
    k : int or None
        Number of couplings to activate (V-groove-only mode). Ignored in
        mixed mode, where the budget is target_rank rows.
    symmetries : list of permutations (each a list/array p with p[i] = image
        of coupling i), or None. Each must be a genuine symmetry of the
        system (same lambda_min for a design and its image) -- verify
        before passing one in. In mixed mode these are candidate
        permutations (TypedCandidates.lift_perm).
    fixed_active : couplings that must be active (e.g. leaf-panel ones).
    prune_rel_tol : relative pruning tolerance (bound <= incumbent*(1+tol)).
    n_rank_draws : random-theta draws for the generic-rank test.
    rows, site_of : (m,) int arrays, or None for V-groove-only mode.
    branch_rule : 'fractional' (most-fractional z) or 'symmetry_first'
        (most-fractional among the mirror pairs the symmetry test is
        waiting on; falls back to 'fractional' when there are none).
    screen_frac : None (off: every evaluated leaf gets all restarts) or a
        fraction f in (0, 1]: one-restart screen at f * incumbent (see
        module docstring). 0.8 is the value proposed in sec 7.15.
    screen_recheck : how many screened leaves (highest first-restart value)
        get the full evaluation after the search. Ignored without a screen.
    bound_margin : relative safety margin on every SDP bound (sec 7.18):
        a bound b is used as b * (1 + bound_margin) for pruning and in the
        certified upper bound, covering solver inaccuracy ("optimal_
        inaccurate" Clarabel solves were low by up to 1.5e-4 relative on
        the gore). Default 0 reproduces earlier runs.

    Composite candidates (e.g. full_flasher_system.CyclicCoupling orbits,
    which have .copies): rows per candidate come from .n_rows, the
    per-crease rule (<= 6 rows between two panels) is applied per copy,
    and the panel-subset cut rules are skipped (they assume one panel pair
    per candidate, and enumerating 2^(n_panels-1) subsets is infeasible
    for the flasher). The subset cuts also need n_panels <= MAX_CUT_PANELS.
    """

    MAX_CUT_PANELS = 14

    def __init__(self, evaluator, k=None, symmetries=None, fixed_active=(),
                 prune_rel_tol=1e-4, n_rank_draws=3, seed=0, verbose=True,
                 rows=None, site_of=None, branch_rule='fractional',
                 screen_frac=None, screen_recheck=20, bound_margin=0.0):
        if bound_margin < 0:
            raise ValueError(f"bound_margin must be >= 0, got {bound_margin}")
        self.bound_margin = float(bound_margin)
        if branch_rule not in ('fractional', 'symmetry_first'):
            raise ValueError(f"unknown branch_rule {branch_rule!r}")
        if screen_frac is not None and not 0.0 < screen_frac <= 1.0:
            raise ValueError(f"screen_frac must be in (0, 1], got {screen_frac}")
        self.screen_frac = screen_frac
        self.screen_recheck = int(screen_recheck)
        self.branch_rule = branch_rule
        self.ev = evaluator
        self.system = evaluator.system
        self.m = evaluator.m
        self.k = k
        self.target_rank = evaluator.target_rank
        self.length_scale = evaluator.length_scale
        self.mixed = rows is not None
        if self.mixed:
            self.rows = np.asarray(rows, dtype=int)
            self.site_of = (np.arange(self.m) if site_of is None
                            else np.asarray(site_of, dtype=int))
            self.budget = self.target_rank
        else:
            # V-groove-only: rows from the couplings (2, or 10 for a 5-copy orbit)
            self.rows = np.array([getattr(c, 'n_rows', ROWS_PER_COUPLING)
                                  for c in self.system.couplings], dtype=int)
            if len(set(self.rows.tolist())) != 1:
                raise ValueError("V-groove-only mode needs equal rows per candidate; "
                                 "pass rows/site_of for mixed types")
            self.site_of = np.arange(self.m)
            self.budget = int(self.rows[0]) * k
        self.siblings = [[j for j in range(self.m)
                          if j != i and self.site_of[j] == self.site_of[i]]
                         for i in range(self.m)]
        self.symmetries = [np.asarray(p, dtype=int) for p in (symmetries or [])]
        self.fixed_active = sorted(int(i) for i in fixed_active)
        self.prune_rel_tol = prune_rel_tol
        self.n_rank_draws = n_rank_draws
        self.seed = seed
        self.verbose = verbose

        # Panel pair per coupling, for cut counting
        self.n_panels = len(self.system.panels)
        self.ends = [(c.panel_A.id, c.panel_B.id) for c in self.system.couplings]
        # (panel pair, rows) per physical copy, for the per-crease rule
        self.pair_rows = [[(frozenset((q.panel_A.id, q.panel_B.id)), q.n_rows)
                           for q in c.copies] if hasattr(c, 'copies')
                          else [(frozenset(self.ends[i]), None)]
                          for i, c in enumerate(self.system.couplings)]
        self.composite = any(hasattr(c, 'copies') for c in self.system.couplings)
        panels = list(range(self.n_panels))
        self.cuts = []                     # (S as frozenset), each split once
        if not self.composite and self.n_panels <= self.MAX_CUT_PANELS:
            for r in range(1, self.n_panels):
                for S in combinations(panels[1:], r - 1):
                    S = frozenset((0,) + S)
                    if len(S) < self.n_panels:
                        self.cuts.append(S)
        elif not self.composite:
            raise ValueError(f"{self.n_panels} panels: subset cut rules would enumerate "
                             f"2^{self.n_panels - 1} subsets")

    # ── node tests ──────────────────────────────────────────────────────
    def _site_rows(self, fa, und):
        """{site: rows} for the forced-active candidate at each taken site,
        and the most rows any undecided candidate offers at each free site."""
        best = {int(self.site_of[i]): int(self.rows[i]) for i in fa}
        taken = set(best)
        for i in und:
            s = int(self.site_of[i])
            if s not in taken:
                best[s] = max(best.get(s, 0), int(self.rows[i]))
        return best, taken

    def _completion(self, fa, und):
        """(rows forced, most rows reachable, the candidates achieving that
        maximum: the largest-row undecided candidate at each free site)."""
        r_fa = int(sum(self.rows[i] for i in fa))
        taken = {int(self.site_of[i]) for i in fa}
        pick = {}
        for i in und:
            s = int(self.site_of[i])
            if s not in taken and (s not in pick or self.rows[i] > self.rows[pick[s]]):
                pick[s] = i
        return r_fa, r_fa + int(sum(self.rows[i] for i in pick.values())), sorted(pick.values())

    def _n_completions(self, fa, und):
        """Number of complete designs consistent with a node: forced_active
        plus at most one undecided candidate per free site, exactly the row
        budget. Ignores the cut / symmetry / rank rules -- it measures the
        node's share of the design space, for progress reporting only."""
        need = self.budget - int(sum(self.rows[i] for i in fa))
        if need < 0:
            return 0
        taken = {int(self.site_of[i]) for i in fa}
        by_site = {}
        for i in und:
            s = int(self.site_of[i])
            if s not in taken:
                by_site.setdefault(s, []).append(int(self.rows[i]))
        ways = [1] + [0] * need          # ways[t]: choices so far using t rows
        for rs in by_site.values():
            new = ways[:]                # the site left empty
            for r in rs:
                for t in range(r, need + 1):
                    new[t] += ways[t - r]
            ways = new
        return ways[need]

    def _open_fraction(self, nodes, n_total):
        """Share of the design space still under the given stack entries
        (fa, fi[, carried bound])."""
        n = 0
        for node in nodes:
            fa, fi = node[0], node[1]
            und = [i for i in range(self.m) if i not in fa and i not in fi]
            n += self._n_completions(fa, und)
        return n / n_total if n_total else 0.0

    def _fingerprint(self, certify, certify_start):
        """What a checkpoint must match to be resumed by this search."""
        return dict(m=int(self.m), k=self.k, budget=int(self.budget),
                    target_rank=int(self.target_rank), rows=[int(r) for r in self.rows],
                    site_of=[int(s) for s in self.site_of], seed=self.seed,
                    bound_margin=self.bound_margin, inaccurate_pad=INACCURATE_PAD,
                    n_rank_draws=self.n_rank_draws, branch_rule=self.branch_rule,
                    fixed_active=list(self.fixed_active),
                    symmetries=[[int(v) for v in p] for p in self.symmetries],
                    certify=certify if certify is None or certify == 'max' else float(certify),
                    certify_start=float(certify_start))

    def _cut_ok(self, fa, und):
        # All rules assume exact constraint (rows == target_rank); skip
        # them otherwise rather than prune something valid.
        if self.budget != self.target_rank:
            return True
        crease_rows = {}
        for i in fa:
            for pair, r in self.pair_rows[i]:
                r = int(self.rows[i]) if r is None else int(r)
                crease_rows[pair] = crease_rows.get(pair, 0) + r
                if crease_rows[pair] > 6:
                    return False
        if self.composite:
            return True
        site_rows, _ = self._site_rows(fa, und)
        site_ends = {int(self.site_of[i]): self.ends[i] for i in range(self.m)}
        for S in self.cuts:
            cross = sum(r for s, r in site_rows.items()
                        if (site_ends[s][0] in S) != (site_ends[s][1] in S))
            if cross < 6:
                return False
            for side, size in ((S, len(S)), (None, self.n_panels - len(S))):
                if side is None:
                    inside = sum(self.rows[i] for i in fa if self.ends[i][0] not in S
                                 and self.ends[i][1] not in S)
                else:
                    inside = sum(self.rows[i] for i in fa
                                 if self.ends[i][0] in S and self.ends[i][1] in S)
                if inside > 6 * (size - 1):
                    return False
        return True

    def _symmetry_ok(self, x):
        """x: array of 1 (on), 0 (off), -1 (undecided). Keep the design only
        if it is >= each symmetric image in lexicographic order; discard
        only when that is already certain to fail."""
        for p in self.symmetries:
            y = x[p]
            for xi, yi in zip(x, y):
                if xi < 0 or yi < 0:
                    break              # undetermined from here on
                if xi != yi:
                    if xi < yi:
                        return False   # certain: the image is larger
                    break              # certain: x is larger
        return True

    def _symmetry_pending(self, x):
        """Couplings the symmetry test is waiting on: for each symmetry not
        yet settled, the first position i whose comparison x[i] vs x[p[i]]
        is undetermined contributes the undecided ones of {i, p[i]}."""
        pending = set()
        for p in self.symmetries:
            for i, pi in enumerate(p):
                xi, yi = x[i], x[pi]
                if xi < 0 or yi < 0:
                    pending.update(j for j in (i, int(pi)) if x[j] < 0)
                    break
                if xi != yi:
                    break              # settled for this symmetry
        return pending

    def _reference(self, fa, und, key):
        rng = np.random.default_rng([self.seed, 7, *key])
        union = set(fa) | set(und)
        for _ in range(self.n_rank_draws):
            theta = rng.uniform(0, np.pi, size=self.m)
            if _rank_full(self.system, union, self.target_rank, theta, self.length_scale):
                return theta
        return None

    # ── search ──────────────────────────────────────────────────────────
    def run(self, incumbent_active=None, max_nodes=200000, max_sec=None,
            log_every=None, certify=None, certify_start=0.0,
            checkpoint_path=None, checkpoint_every_sec=600.0, resume=False):
        """max_sec: stop after this many seconds (of this call, not counting
        a resumed run's earlier sessions). log_every: print progress every
        this many nodes.

        ANYTIME BOUND. Every node on the stack carries the bound of the
        node it came from (min over its ancestors' bounds: a node's
        relaxation contains every design below it). So when the search
        stops early, max(threshold, bounds of leaves kept, bounds carried
        by the open nodes) is still a valid upper bound on every design.
        Returned as 'anytime_upper_bound' (and 'open_bound', the open
        nodes' part). It is inf if an open node has no finite ancestor
        bound (the root, or below SDP failures only).

        LEAF SDP FAILURES. A leaf whose bound SDP fails (reference found,
        solve failed) is listed in 'leaf_sdp_errors' (set, reason, fallback
        bound). Its fallback is the bound it carried from its ancestors,
        which enters the anytime bound; inf if there is none. In the
        default search the 'certified_upper_bound' stays inf in that case,
        as before; the list says which designs to re-solve.

        Leaf bounds are padded exactly like node bounds (padded_leaf_bound):
        bound_margin, plus INACCURATE_PAD for 'optimal_inaccurate' solves
        (counted in stats 'leaves_relaxed').

        certify: None (default) = the usual search for the best design.
        Otherwise a BOUND-ONLY CERTIFICATE SEARCH (KINEMATIC_COUPLING_
        SUMMARY.md sec 7.20) that never evaluates a leaf, so it finds no
        design, only a certified upper bound on every design's lambda_min:

          'max'   threshold U starts at certify_start and rises to each
                  leaf bound that beats it. Nodes and leaves with bound
                  <= U are pruned. Certificate: final U = max(certify_start,
                  largest bound of a leaf not pruned by an ancestor). A
                  node's bound can be below the leaf bounds under it
                  (bounds depend on the reference angles), so this is <=
                  the largest leaf bound, and never looser than what a
                  complete design search would certify (that search
                  prunes at the lower incumbent, so it evaluates every
                  leaf this one keeps, and more), at ~1 bound solve per
                  leaf. Any certify_start is valid; one above the true
                  value just returns itself (with no leaves above it).
          float   fixed level L: prune at <= L, list every leaf above it.
                  Certificate: L if the list is empty, else the list's
                  largest bound. The list is exactly the designs blocking
                  "no design exceeds L".

        Every leaf bound above the threshold when visited is returned in
        'leaves_above' (set, bound), sorted by bound. Pruning uses no
        prune_rel_tol here (the certificate is the threshold itself);
        bound_margin and the relaxed-tolerance pad apply as usual.
        incumbent_active is not allowed (nothing is evaluated);
        'active' is None and 'lambda_min' 0.0. In certify mode the
        'certified_upper_bound' IS the anytime bound (valid whether or not
        the search completed; check 'complete').

        CHECKPOINT / RESUME (certify mode only): with checkpoint_path, the
        search state (stack with carried bounds, threshold, leaves above,
        leaf SDP failures, trace, stats) is written atomically every
        checkpoint_every_sec and when the run stops. resume=True continues
        from that file (which must exist and match this search: same
        system size, budget, rows, seed, margin, certify mode and start),
        reproducing the uninterrupted run exactly. max_nodes counts nodes
        over all sessions."""
        if certify is not None:
            if incumbent_active is not None:
                raise ValueError("certify mode evaluates nothing; don't pass incumbent_active")
            if certify != 'max' and not isinstance(certify, (int, float)):
                raise ValueError(f"certify must be None, 'max' or a level, got {certify!r}")
        elif checkpoint_path is not None or resume:
            raise ValueError("checkpoint/resume is only supported in certify mode")
        if resume and checkpoint_path is None:
            raise ValueError("resume=True needs checkpoint_path")
        t0 = time.perf_counter()
        st = dict(nodes=0, pruned_cardinality=0, pruned_cut=0, pruned_symmetry=0,
                  pruned_rank=0, pruned_bound=0, sdp_errors=0, sdp_relaxed=0, leaves_sdp_errors=0, leaves=0,
                  leaves_pruned_bound=0, leaves_infeasible=0, leaves_evaluated=0,
                  incumbent_updates=0, leaves_screened=0, screen_rechecked=0,
                  screen_recheck_updates=0, leaves_eval_errors=0, leaves_relaxed=0)
        inc_set, inc_lam = None, 0.0
        if incumbent_active is not None:
            r = self.ev.evaluate(incumbent_active)
            if r['feasible']:
                inc_set, inc_lam = sorted(incumbent_active), r['lambda_min']
        start_lam = inc_lam
        evaluated_leaves = []       # (set, bound, achieved, screened, error)
        trace = []                  # incumbent (certify 'max': threshold) history
        rechecks = []               # (set, first-restart value, full value)
        cert_u = (float(certify_start) if certify == 'max' else
                  float(certify) if certify is not None else None)
        leaves_above = []           # certify mode: (set, bound) above the threshold
        leaf_errors = []            # (set, reason, fallback bound carried from ancestors)

        def thresh():
            if certify is not None:
                return cert_u
            return inc_lam * (1 + self.prune_rel_tol)

        root_fi = sorted({j for i in self.fixed_active for j in self.siblings[i]})
        # (forced_active, forced_inactive, bound carried from ancestors)
        stack = [(tuple(self.fixed_active), tuple(root_fi), float('inf'))]
        n_designs = self._n_completions(              # root count (progress reporting)
            stack[0][0], [i for i in range(self.m)
                          if i not in stack[0][0] and i not in stack[0][1]])
        elapsed_before = 0.0        # earlier sessions of a resumed run
        fingerprint = self._fingerprint(certify, certify_start)
        if resume:
            with open(checkpoint_path, encoding='utf-8') as f:
                ck = json.load(f)
            if ck.get('version') != CHECKPOINT_VERSION or ck.get('fingerprint') != fingerprint:
                raise ValueError(f"checkpoint {checkpoint_path} is for a different search: "
                                 f"{ck.get('fingerprint')} vs. {fingerprint}")
            stack = [(tuple(a), tuple(b), _float_json(pb)) for a, b, pb in ck['stack']]
            cert_u = _float_json(ck['cert_u'])
            leaves_above = [(list(s), float(b)) for s, b in ck['leaves_above']]
            leaf_errors = [(list(s), r, _float_json(pb)) for s, r, pb in ck['leaf_errors']]
            trace = ck['trace']
            st.update(ck['stats'])
            elapsed_before = float(ck['elapsed_sec'])
            if self.verbose:
                print(f"    resumed from {checkpoint_path}: {st['nodes']} nodes done, stack "
                      f"{len(stack)}, threshold {cert_u:.6e}, {elapsed_before:.0f}s earlier",
                      flush=True)

        def save_checkpoint():
            ck = dict(version=CHECKPOINT_VERSION, fingerprint=fingerprint,
                      stack=[[list(a), list(b), _json_float(pb)] for a, b, pb in stack],
                      cert_u=_json_float(cert_u),
                      leaves_above=[[list(s), float(b)] for s, b in leaves_above],
                      leaf_errors=[[list(s), r, _json_float(pb)] for s, r, pb in leaf_errors],
                      trace=trace, stats=st,
                      elapsed_sec=elapsed_before + time.perf_counter() - t0)
            tmp = checkpoint_path + '.tmp'
            with open(tmp, 'w', encoding='utf-8') as f:
                json.dump(ck, f)
            os.replace(tmp, checkpoint_path)       # atomic: never a half-written file

        last_ck = time.perf_counter()
        while stack and st['nodes'] < max_nodes:
            if max_sec is not None and time.perf_counter() - t0 > max_sec:
                break
            if checkpoint_path and time.perf_counter() - last_ck > checkpoint_every_sec:
                save_checkpoint()
                last_ck = time.perf_counter()
            fa, fi, pb = stack.pop()
            st['nodes'] += 1
            if log_every and st['nodes'] % log_every == 0:
                n_scr = (f" ({st['leaves_screened']} screened)"
                         if self.screen_frac else "")
                what = (f"incumbent {inc_lam:.6f}, leaves evaluated "
                        f"{st['leaves_evaluated']}{n_scr}" if certify is None else
                        f"threshold {cert_u:.6e}, leaves bounded "
                        f"{st['leaves'] - st['leaves_infeasible']}, above {len(leaves_above)}")
                print(f"    [{time.perf_counter() - t0:7.0f}s] nodes {st['nodes']}, "
                      f"stack {len(stack)}, depth {len(fa) + len(fi)}, {what}, "
                      f"pruned bound/sym/rank/cut {st['pruned_bound']}/"
                      f"{st['pruned_symmetry']}/{st['pruned_rank']}/{st['pruned_cut']}, "
                      f"open {100 * self._open_fraction(stack + [(fa, fi, pb)], n_designs):.4g}% "
                      f"of designs",
                      flush=True)
            if certify is not None and pb <= thresh():
                # the carried bound already rules it out (the threshold has
                # risen since it was pushed): no SDP needed
                st['pruned_bound'] += 1
                continue
            und = [i for i in range(self.m) if i not in fa and i not in fi]

            # cardinality, and normalize forced completions to leaves
            r_fa, r_most, pick = self._completion(fa, und)
            if r_fa > self.budget or r_most < self.budget:
                st['pruned_cardinality'] += 1
                continue
            if r_fa == self.budget or r_most == self.budget:
                leaf = sorted(fa) if r_fa == self.budget else sorted(set(fa) | set(pick))
                x = np.zeros(self.m, dtype=int); x[leaf] = 1
                if not self._symmetry_ok(x):
                    st['pruned_symmetry'] += 1
                    continue
                st['leaves'] += 1
                # margin (sec 7.18) and, for a relaxed-tolerance solve, the
                # same 1% pad node bounds get
                status, b, lref, sstat = padded_leaf_bound(self.ev, leaf, self.bound_margin)
                if status == 'unresolved' and lref is not None:
                    # a reference WAS found, so the SDP itself failed: this
                    # leaf can't be bounded or ruled out. Record it; the bound
                    # it carries from its ancestors still covers it.
                    st['leaves_sdp_errors'] += 1
                    leaf_errors.append((leaf, self.ev.bound_info(leaf).get('reason')
                                        if hasattr(self.ev, 'bound_info') else None, pb))
                    if self.verbose:
                        print(f"    leaf SDP failed {leaf} (node {st['nodes']}); fallback "
                              f"bound {pb:.6e}", flush=True)
                    continue
                if status != 'bounded':
                    st['leaves_infeasible'] += 1
                    continue
                st['leaves_relaxed'] += (sstat == 'optimal_inaccurate')
                if b <= thresh():
                    st['leaves_pruned_bound'] += 1
                    continue
                if certify is not None:
                    # bound-only: record the leaf; in 'max' mode it becomes
                    # the new threshold. Never evaluated.
                    leaves_above.append((leaf, b))
                    if certify == 'max':
                        cert_u = b
                        trace.append(dict(node=st['nodes'], threshold=b, active=leaf,
                                          elapsed_sec=elapsed_before + time.perf_counter() - t0))
                        if self.verbose:
                            print(f"    new threshold {b:.6e} {leaf} (node {st['nodes']})")
                    continue
                st['leaves_evaluated'] += 1
                if self.screen_frac is not None and inc_lam > 0:
                    r = self.ev.evaluate(leaf, stop_below=self.screen_frac * inc_lam)
                else:
                    r = self.ev.evaluate(leaf)
                screened = bool(r.get('screened', False))
                st['leaves_screened'] += screened
                # a bounded leaf has a full-rank reference, so an infeasible
                # evaluation here is a failure (e.g. persistent multiplicity,
                # sec 7.20), not a proof of rank deficiency: count it
                st['leaves_eval_errors'] += (not r['feasible'])
                evaluated_leaves.append([leaf, b, r['lambda_min'] if r['feasible'] else 0.0,
                                         screened, r.get('error')])
                if r['feasible'] and r['lambda_min'] > inc_lam:
                    inc_set, inc_lam = leaf, r['lambda_min']
                    st['incumbent_updates'] += 1
                    trace.append(dict(node=st['nodes'], lambda_min=inc_lam, active=leaf,
                                      elapsed_sec=time.perf_counter() - t0))
                    if self.verbose:
                        print(f"    new incumbent {inc_lam:.6f} {leaf} (node {st['nodes']})")
                continue

            if not self._cut_ok(fa, und):
                st['pruned_cut'] += 1
                continue
            x = -np.ones(self.m, dtype=int); x[list(fa)] = 1; x[list(fi)] = 0
            if not self._symmetry_ok(x):
                st['pruned_symmetry'] += 1
                continue
            key = tuple(int(v) for v in x + 1)
            ref = self._reference(fa, und, key)
            if ref is None:
                st['pruned_rank'] += 1
                continue
            try:
                mixed_kw = dict(rows=self.rows, sites=self.site_of) if self.mixed else {}
                res = sdp_topology_bound(self.system, list(fa), list(fi), und, self.k,
                                         length_scale=self.length_scale,
                                         target_rank=self.target_rank, ref_thetas=ref,
                                         registry=self.ev.registry, **mixed_kw)
                b, z = res['t'] * (1 + self.bound_margin), res['z']
                if res.get('solver_status') == 'optimal_inaccurate':
                    # solved only at relaxed tolerances (sdp_theta_optimizer
                    # ._solve retry): ~0.3% scatter seen, so pad by 1%
                    st['sdp_relaxed'] += 1
                    b *= 1 + INACCURATE_PAD
            except (RuntimeError, ValueError):
                st['sdp_errors'] += 1          # can't bound: branch, never prune
                b, z = float('inf'), np.full(len(und), 0.5)
            if b <= thresh():
                st['pruned_bound'] += 1
                continue

            frac = np.abs(np.asarray(z, dtype=float) - 0.5)
            if self.branch_rule == 'symmetry_first':
                pending = self._symmetry_pending(x)
                if pending:
                    frac = np.where([u in pending for u in und], frac, np.inf)
            j = int(np.argmin(frac))
            v = und[j]
            # children carry the tightest bound known for them: this node's
            # (inf after an SDP failure) or one inherited from an ancestor
            cb = min(b, pb)
            on = (tuple(sorted(fa + (v,))),
                  tuple(sorted(set(fi) | {j for j in self.siblings[v] if j in und})), cb)
            off = (fa, tuple(sorted(fi + (v,))), cb)
            # depth-first: push the preferred child last so it pops first
            stack.extend([off, on] if z[j] >= 0.5 else [on, off])

        complete = not stack
        open_fraction = self._open_fraction(stack, n_designs)
        # every design not yet decided lies under an open node, and is <= the
        # bound that node carries
        open_bound = max([pb for _, _, pb in stack], default=0.0)
        errors_out = [dict(active=s, reason=r, fallback_bound=pb) for s, r, pb in leaf_errors]

        def anytime(base):
            return max([base, open_bound] + [pb for _, _, pb in leaf_errors])

        # Screen recheck: full evaluation of the most promising screened
        # leaves. Can only raise the incumbent; the bound-based certificate
        # below is unaffected (screened leaves' bounds are already in it).
        if certify is not None:
            # certificate: every pruned node / leaf is <= the threshold at the
            # time, which never exceeds cert_u ('max') or the level; every
            # leaf above it is <= its own bound; every failed leaf is <= the
            # bound it carried; every undecided design is <= its open node's
            ub = anytime(max([cert_u] + [b for _, b in leaves_above]))
            if checkpoint_path:
                save_checkpoint()
            leaves_above.sort(key=lambda e: -e[1])
            return dict(certify=certify, certify_start=float(certify_start),
                        active=None, lambda_min=0.0, certified_upper_bound=ub,
                        anytime_upper_bound=ub, open_bound=open_bound,
                        complete=complete, stats=st, threshold_trace=trace,
                        leaves_above=[dict(active=s, bound=b) for s, b in leaves_above],
                        leaf_sdp_errors=errors_out,
                        n_designs=n_designs, open_fraction=open_fraction,
                        elapsed_sec=time.perf_counter() - t0,
                        elapsed_total_sec=elapsed_before + time.perf_counter() - t0)

        if self.screen_frac is not None and self.screen_recheck > 0:
            screened = sorted((e for e in evaluated_leaves if e[3]), key=lambda e: -e[2])
            for e in screened[:self.screen_recheck]:
                first = e[2]
                r = self.ev.evaluate(e[0])
                st['screen_rechecked'] += 1
                if not r['feasible']:
                    # the full evaluation failed after the screened restart
                    # succeeded (sec 7.20): keep the screened value, don't zero it
                    e[4] = r.get('error', 'infeasible')
                    rechecks.append(dict(active=e[0], first_restart=first, full=None,
                                         error=e[4]))
                    continue
                full = r['lambda_min']
                e[2], e[3] = full, False
                rechecks.append(dict(active=e[0], first_restart=first, full=full))
                if r['feasible'] and full > inc_lam:
                    inc_set, inc_lam = e[0], full
                    st['incumbent_updates'] += 1
                    st['screen_recheck_updates'] += 1
                    trace.append(dict(node='recheck', lambda_min=inc_lam, active=e[0],
                                      elapsed_sec=time.perf_counter() - t0))
                    if self.verbose:
                        print(f"    new incumbent {inc_lam:.6f} {e[0]} (screen recheck)")

        ub = max([thresh()] + [e[1] for e in evaluated_leaves])
        any_ub = anytime(ub)
        if not complete or st['leaves_sdp_errors']:
            ub = float('inf')      # unfinished, or a leaf whose bound SDP failed
        return dict(active=inc_set, lambda_min=inc_lam, start_lambda_min=start_lam,
                    certified_upper_bound=ub, certified_gap=ub - inc_lam,
                    anytime_upper_bound=any_ub, open_bound=open_bound,
                    leaf_sdp_errors=errors_out,
                    complete=complete, stats=st, incumbent_trace=trace,
                    evaluated_leaves=[dict(active=s, bound=b, lambda_min=l, screened=sc,
                                           **({'error': er} if er else {}))
                                      for s, b, l, sc, er in evaluated_leaves],
                    screen_rechecks=rechecks, n_designs=n_designs,
                    open_fraction=open_fraction,
                    elapsed_sec=time.perf_counter() - t0)

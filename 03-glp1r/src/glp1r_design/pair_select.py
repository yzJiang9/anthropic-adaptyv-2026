"""Selection under the pairwise-identity constraint beyond greedy-by-rank (docs/pairwise_identity_spec.md sections 5-8).

* ``optimise_selection``: the compatibility graph on a window of the best candidates (edge = identity <= threshold) is solved as a maximum-weight clique. Weights are a
  monotone transform of the composite order (w = A + (n - position)) with A larger than any possible sum of order terms, so the clique with the MOST members wins and the
  order decides only among sets of equal size. Step 1: the relaxed problem (no cluster caps) is solved with networkx ``max_weight_clique`` (seconds): its weight is a global
  upper bound and, when its optimum respects the caps, the answer. Step 2: the per-cluster caps of the ranker (at most ``max_per`` selected members per pose group /
  sequence cluster / root lineage; they are not pairwise) are enforced INSIDE an exact bit-set branch and bound with a weighted-colouring bound (``capped_max_weight_clique``),
  started from the greedy list and stopped at the relaxed bound, at the proven optimum or at the wall-clock limit. The result is never smaller than the greedy list (the
  greedy list is the incumbent and the fall-back; a tie keeps the greedy list unless the composite-order weight is strictly larger); when the limit is hit the best list found
  so far is kept (which is the greedy list if nothing better was found). When the optimum has more than ``cap`` members the best-ranked ``cap`` of them are taken (their count
  is already the cap), then improved by ``polish_swaps`` (single swaps to better-ranked compatible candidates: the objective is the number first, THEN the total weight; a local
  optimum, not a proven weight-optimal set). An earlier scheme that re-solved the relaxed problem once per violated cap (branching) did not finish within
  120 s on the real provisional window (206 candidates, density 0.56: 264 solver calls) and fell back to the greedy list (10 of 20); the integrated search solves it exactly in
  about a second (16).
* ``pool_analysis``: sensitivity of the achievable list size to the threshold on the depth-complete, cleared, otherwise eligible pool.
* ``priority_table``: for gated-in candidates that are not yet depth-complete or not yet novelty-screened, how many already selected / pool candidates they are
  compatible with and whether adding them would enlarge the maximum compatible set (exact decision: a clique of the current maximum size lies entirely within the
  candidate's compatible neighbours, which is equivalent to re-solving the maximum-weight clique with the candidate added).
"""
from __future__ import annotations

import contextlib
import signal
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence

import networkx as nx
import numpy as np

from . import pair_identity as PI

Key = tuple[str, str]


class DeadlineExceeded(Exception):
    """The wall-clock limit of a solver call was reached."""


def run_limited(fn: Callable[[], Any], seconds: float | None) -> Any:
    """Call ``fn`` and raise DeadlineExceeded after ``seconds`` of wall-clock time. In the main thread the limit interrupts the (pure python) solver through an interval
    timer; elsewhere the call runs in a daemon thread that is abandoned at the limit. ``None`` = no limit."""
    if seconds is None:
        return fn()
    if seconds <= 0:
        raise DeadlineExceeded()
    if threading.current_thread() is threading.main_thread() and hasattr(signal, "setitimer"):
        def handler(signum, frame):
            raise DeadlineExceeded()

        t0 = time.monotonic()
        old_handler = signal.signal(signal.SIGALRM, handler)
        old_timer = signal.setitimer(signal.ITIMER_REAL, float(seconds))
        try:
            return fn()
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, old_handler)
            if old_timer[0] > 0:                                     # an outer timer (e.g. a test timeout) keeps running with its remaining time
                signal.setitimer(signal.ITIMER_REAL, max(1e-3, old_timer[0] - (time.monotonic() - t0)), old_timer[1])
    box: dict[str, Any] = {}

    def target():
        try:
            box["v"] = fn()
        except BaseException as e:                                   # noqa: BLE001 - re-raised in the caller
            box["e"] = e

    th = threading.Thread(target=target, daemon=True)
    th.start()
    th.join(float(seconds))
    if th.is_alive():
        raise DeadlineExceeded()
    if "e" in box:
        raise box["e"]
    return box["v"]


# --------------------------------------------------------------------------------------------- graph helpers


def adjacency_masks(M: np.ndarray, threshold: float) -> list[int]:
    """Bit masks of the compatibility graph: bit j of mask i is set when identity(i, j) <= threshold (i != j)."""
    n = len(M)
    ok = M <= threshold + PI.TOLERANCE
    np.fill_diagonal(ok, False)
    return [int(sum(1 << int(j) for j in np.flatnonzero(ok[i]))) for i in range(n)]


def graph_from_masks(adj: Sequence[int], weights: Sequence[int] | None = None) -> nx.Graph:
    G = nx.Graph()
    for i in range(len(adj)):
        if weights is None:
            G.add_node(i)
        else:
            G.add_node(i, weight=int(weights[i]))
    for i, m in enumerate(adj):
        j = m >> (i + 1)
        k = i + 1
        while j:
            if j & 1:
                G.add_edge(i, k)
            j >>= 1
            k += 1
    return G


def max_clique_size(adj: Sequence[int], time_limit_s: float | None = None) -> int | None:
    """Clique number of the graph given by bit masks (networkx), None when the time limit was hit."""
    G = graph_from_masks(adj)
    if G.number_of_nodes() == 0:
        return 0
    try:
        cl, _w = run_limited(lambda: nx.max_weight_clique(G, weight=None), time_limit_s)
    except DeadlineExceeded:
        return None
    return len(cl)


def has_clique(adj: Sequence[int], mask: int, k: int, check: Callable[[], None] | None = None) -> bool:
    """Does the vertex set ``mask`` contain a clique of ``k`` vertices? Branch and bound with a greedy-colouring bound (exact). ``check`` is called now and then
    and may raise DeadlineExceeded."""
    if k <= 0:
        return True
    counter = [0]

    def expand(P: int, need: int) -> bool:
        if need == 0:
            return True
        if P.bit_count() < need:
            return False
        counter[0] += 1
        if check is not None and counter[0] % 512 == 0:
            check()
        order: list[tuple[int, int]] = []              # greedy colouring: (vertex, colour), colours non-decreasing
        Q, colour = P, 0
        while Q:
            colour += 1
            R = Q
            while R:
                low = R & -R
                v = low.bit_length() - 1
                R &= ~low & ~adj[v]
                Q &= ~low
                order.append((v, colour))
        for v, colour in reversed(order):
            if colour < need:
                return False
            if expand(P & adj[v], need - 1):
                return True
            P &= ~(1 << v)
        return False

    return expand(mask, k)


# --------------------------------------------------------------------------------------------- optimisation of a selected list


def polish_swaps(chosen: Sequence[int], adj: Sequence[int], group_of: Sequence[Sequence[int]], allowed: Sequence[int]) -> tuple[list[int], int]:
    """Deterministic 1-swap hill climbing on a compatible set (window positions, best rank = smallest position). Repeatedly replace a member by the BEST-ranked candidate outside
    the set that is better ranked than it, compatible (``adj``) with all other members and does not exceed a cluster capacity (``group_of`` / ``allowed``: members of group g
    allowed in total). The size never changes; the total of (n - position) strictly increases with every swap, so the loop ends. Returns (positions sorted, number of swaps).
    Why: when the optimum has more members than the list cap, the best-ranked ``cap`` members of ONE optimum are not the best-ranked compatible set of that size (measured on the
    real final pool 2026-10-18: total rank weight 2173 -> 2418 of a possible 2440 found by a 120 s search); the objective is the number first and THEN the total weight."""
    cur = sorted(chosen)
    n = len(adj)
    n_swaps = 0
    cnt = [0] * len(allowed)
    for v in cur:
        for g in group_of[v]:
            cnt[g] += 1
    changed = True
    while changed:
        changed = False
        for m in reversed(cur):                                        # the worst-ranked member first
            others = 0
            for o in cur:
                if o != m:
                    others |= 1 << o
            for g in group_of[m]:
                cnt[g] -= 1
            repl = None
            for c in range(m):                                         # better-ranked candidates only, best first
                if (adj[c] & others) != others or (1 << c) & others:
                    continue
                if all(cnt[g] + 1 <= allowed[g] for g in group_of[c]):
                    repl = c
                    break
            if repl is None:
                for g in group_of[m]:
                    cnt[g] += 1
                continue
            for g in group_of[repl]:
                cnt[g] += 1
            cur = sorted([o for o in cur if o != m] + [repl])
            n_swaps += 1
            changed = True
            break
    return cur, n_swaps


@dataclass
class OptResult:
    selected: list[int]                                  # candidate indices, rank order
    status: str                                          # optimal | time_limit | trivial | no_gain
    info: dict[str, Any] = field(default_factory=dict)


def _violation(clique: Sequence[int], nodes: Sequence[int], memberships: Callable[[int], Sequence[Key]], base: Mapping[Key, int],
               max_per: int) -> tuple[Key, list[int]] | None:
    groups: dict[Key, list[int]] = {}
    for p in clique:
        for key in memberships(nodes[p]):
            groups.setdefault(key, []).append(p)
    for key in sorted(groups):
        if base.get(key, 0) + len(groups[key]) > max_per:
            return key, sorted(groups[key])
    return None


class _Done(Exception):
    """The search reached its proven upper bound."""


def capped_max_weight_clique(adj: Sequence[int], weights: Sequence[int], group_of: Sequence[Sequence[int]], allowed: Sequence[int], incumbent: Sequence[int], *,
                             upper: int | None = None, deadline: float | None = None) -> tuple[list[int], int, bool, dict[str, int]]:
    """Maximum-weight clique of the graph given by bit masks ``adj`` under per-group capacities, by exact branch and bound (bit-set colouring bound of the weighted
    clique literature). ``weights[v]`` must be positive and non-increasing in ``v`` (vertex order = rank order, so the first vertex of a colour class is its heaviest).
    ``group_of[v]`` lists the group ids of vertex v and ``allowed[g]`` is how many vertices of group g the clique may still contain (the ranker's per-cluster caps minus
    what other lists already use). ``incumbent`` is a feasible clique (the greedy list): the search starts from it, so the result is never lighter than it.
    ``upper`` (e.g. the weight of the relaxed optimum without caps) stops the search as soon as it is reached. Returns (clique, weight, proven_optimal, stats); with a
    ``deadline`` (time.monotonic()) the best clique found so far is returned and ``proven_optimal`` is False."""
    n = len(adj)
    best: dict[str, Any] = {"set": sorted(incumbent), "w": sum(weights[v] for v in incumbent)}
    stats = {"nodes": 0}
    n_groups = len(allowed)
    key_mask = [0] * n_groups
    for v in range(n):
        for g in group_of[v]:
            key_mask[g] |= 1 << v
    cnt = [0] * n_groups
    P0 = (1 << n) - 1
    for g in range(n_groups):
        if allowed[g] <= 0:
            P0 &= ~key_mask[g]

    def expand(P: int, cur: list[int], cur_w: int) -> None:
        stats["nodes"] += 1
        if deadline is not None and stats["nodes"] % 16 == 0 and time.monotonic() > deadline:
            raise DeadlineExceeded()
        if not P:
            if cur_w > best["w"]:
                best["set"], best["w"] = sorted(cur), cur_w
                if upper is not None and cur_w >= upper:
                    raise _Done()
            return
        order: list[tuple[int, int]] = []              # greedy colouring: (vertex, cumulative weight bound), bounds non-decreasing
        Q, bound = P, 0
        while Q:
            R, first = Q, True
            while R:
                low = R & -R
                v = low.bit_length() - 1
                if first:
                    bound += weights[v]
                    first = False
                R &= ~low & ~adj[v]
                Q &= ~low
                order.append((v, bound))
        for v, ub in reversed(order):
            if cur_w + ub <= best["w"]:
                return
            newP = P & adj[v]
            hit = group_of[v]
            for g in hit:
                cnt[g] += 1
                if cnt[g] >= allowed[g]:
                    newP &= ~key_mask[g]
            cur.append(v)
            try:
                expand(newP, cur, cur_w + weights[v])
            finally:
                cur.pop()
                for g in hit:
                    cnt[g] -= 1
            P &= ~(1 << v)

    proven = True
    try:
        if deadline is not None and time.monotonic() > deadline:
            raise DeadlineExceeded()
        expand(P0, [], 0)
    except _Done:
        proven = True
    except DeadlineExceeded:
        proven = False
    return list(best["set"]), int(best["w"]), proven, stats


def optimise_selection(nodes: Sequence[int], M: np.ndarray, threshold: float, *, cap: int, max_per: int, memberships: Callable[[int], Sequence[Key]],
                       base_counts: Mapping[Key, int], greedy: Sequence[int], order_pos: Mapping[int, int], time_limit_s: float | None, polish: bool = False) -> OptResult:
    """Best compatible list from the window ``nodes`` (candidate indices, best first) with pairwise identity matrix ``M`` (window x window). ``greedy`` is the greedy
    list (the incumbent and the fall-back); ``order_pos`` maps candidate indices to the position in the full composite order (tie rule only). See the module docstring.

    1. the RELAXED problem (compatibility only, no cluster caps) is solved with networkx ``max_weight_clique`` (fast): its weight is a global upper bound, and if its
       optimum already respects the caps it is the answer;
    2. otherwise an exact cap-aware branch and bound (``capped_max_weight_clique``) starts from the greedy list and stops at the relaxed bound, at the proven optimum or
       at the wall-clock limit (then the best list found so far, never lighter than the greedy list, is kept and the status says so)."""
    t0 = time.monotonic()
    n = len(nodes)
    greedy = list(greedy)
    deadline = None if time_limit_s is None else t0 + float(time_limit_s)
    info: dict[str, Any] = {"window": n, "greedy": len(greedy), "solver_calls": 0, "cap_branches": 0, "time_limit_s": time_limit_s}
    if n < 2 or len(greedy) >= cap:
        return OptResult(greedy, "trivial", info | {"reason": "window smaller than 2" if n < 2 else "greedy list already at the cap"})
    adj = adjacency_masks(M, threshold)
    n_edges = sum(m.bit_count() for m in adj) // 2
    info |= {"n_edges": n_edges, "density": round(2.0 * n_edges / (n * (n - 1)), 4)}
    A = n * n + 1
    weights = [A + (n - p) for p in range(n)]
    pos_of = {c: p for p, c in enumerate(nodes)}
    inc = sorted(pos_of[g] for g in greedy if g in pos_of)
    inc_w = sum(weights[p] for p in inc)
    N = len(order_pos) + 1

    key_id: dict[Key, int] = {}
    group_of: list[list[int]] = []
    for p in range(n):
        ids_ = []
        for key in memberships(nodes[p]):
            ids_.append(key_id.setdefault(key, len(key_id)))
        group_of.append(ids_)
    allowed = [0] * len(key_id)
    for key, g in key_id.items():
        allowed[g] = max_per - int(base_counts.get(key, 0))

    def finish(chosen_pos: Sequence[int], status: str, extra: dict[str, Any]) -> OptResult:
        top = sorted(chosen_pos)[:cap]                               # the best-ranked `cap` members of an optimum larger than the cap (a subset of a clique is a clique)
        n_sw = 0
        if polish:                                                   # optional (optimise.polish): the best-ranked compatible set of that size reachable by single swaps (same size, larger weight)
            top, n_sw = polish_swaps(top, adj, group_of, allowed)
            info["polish_swaps"] = n_sw
        cand = [nodes[p] for p in top]

        def tot(lst: Sequence[int]) -> int:
            return sum(N - order_pos.get(c, N) for c in lst)

        better = len(cand) > len(greedy) or (len(cand) == len(greedy) and tot(cand) > tot(greedy))
        info.update(extra)
        info["optimised"] = len(cand)
        if not better:
            reason = "wall-clock limit reached: the greedy list is kept" if status == "time_limit" else "the greedy list is already optimal for the objective"
            return OptResult(greedy, "time_limit" if status == "time_limit" else "no_gain", info | {"reason": reason})
        return OptResult(sorted(cand, key=lambda c: order_pos.get(c, N)), status, info)

    # ---- 1. relaxed problem (no cluster caps): global upper bound
    G = graph_from_masks(adj, weights)
    relaxed_w: int | None = None
    try:
        C, wC = run_limited(lambda: nx.max_weight_clique(G, weight="weight"), None if time_limit_s is None else max(0.0, float(time_limit_s) * 0.5))
        info["solver_calls"] += 1
        relaxed_w = int(wC)
        info["relaxed_clique_size"] = len(C)
        if relaxed_w <= inc_w:
            return finish(inc, "no_gain", {})
        if _violation(C, nodes, memberships, base_counts, max_per) is None:
            return finish(sorted(C), "optimal", {})
    except DeadlineExceeded:
        info["relaxed_clique_size"] = None
    # ---- 2. cap-aware exact search
    best_set, best_w, proven, stats = capped_max_weight_clique(adj, weights, group_of, allowed, inc, upper=relaxed_w, deadline=deadline)
    info["cap_branches"] = stats["nodes"]                           # search nodes (the earlier re-solving scheme counted branches)
    info["search_nodes"] = stats["nodes"]
    if len(best_set) >= cap:
        best_set = best_set[:cap]
    return finish(best_set, "optimal" if proven else "time_limit", {})


# --------------------------------------------------------------------------------------------- pool analysis (sensitivity table, maximum compatible set)


def greedy_size(M: np.ndarray, threshold: float, limit: int | None = None) -> int:
    """Size of the greedy-by-order compatible list (row order = rank order) from the identity matrix; pair rule only, no cluster caps, no cap."""
    sel: list[int] = []
    for p in range(len(M)):
        if not sel or float(M[p, sel].max()) <= threshold + PI.TOLERANCE:
            sel.append(p)
            if limit is not None and len(sel) >= limit:
                break
    return len(sel)


def pool_analysis(M: np.ndarray, thresholds: Sequence[float], cap: int, reserve_target: int, configured: float | None, *,
                  exact_time_limit_s: float | None, exact_max_threshold: float = 0.5, M_union: np.ndarray | None = None) -> list[dict[str, Any]]:
    """Rows {threshold, greedy_list_size, max_compatible_set} on the pool matrix (best-first order; ``M`` = the strict decision matrix, both views). The greedy size is the pair rule
    alone (no cluster caps, no cap on the list). The exact maximum compatible set (networkx clique number) is computed for thresholds <= ``exact_max_threshold`` within
    ``exact_time_limit_s`` per threshold; null otherwise or when the limit is hit. With ``M_union`` (the union view alone) each row also carries ``greedy_list_size_union_only``
    and ``max_compatible_set_union_only``, so that the cost of the local-alignment view is visible."""
    ths = sorted(set(float(t) for t in thresholds) | ({float(configured)} if configured is not None else set()))
    rows = []

    def exact_for(mat: np.ndarray, t: float) -> int | None:
        if len(mat) and t <= exact_max_threshold + 1e-12 and (exact_time_limit_s is None or exact_time_limit_s > 0):
            return max_clique_size(adjacency_masks(mat, t), exact_time_limit_s)
        return None

    for t in ths:
        g = greedy_size(M, t)
        row = {"threshold": round(t, 4), "greedy_list_size": g, "max_compatible_set": exact_for(M, t), "greedy_reaches_cap": bool(g >= cap),
               "greedy_reaches_cap_plus_reserve": bool(g >= cap + reserve_target), "is_configured_threshold": bool(configured is not None and abs(t - configured) < 1e-12)}
        if M_union is not None:
            row["greedy_list_size_union_only"] = greedy_size(M_union, t)
            row["max_compatible_set_union_only"] = exact_for(M_union, t)
        rows.append(row)
    return rows


# --------------------------------------------------------------------------------------------- prioritisation table


def priority_rows(pi: PI.PairIdentity, threshold: float, pool: Sequence[int], M: np.ndarray, ref: Sequence[int], xs: Sequence[int],
                  time_limit_s: float | None) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """For every candidate index in ``xs`` (not members of ``pool``): number of ``ref`` (currently selected) and ``pool`` members it is compatible with, whether it
    conflicts with an external sequence and whether adding it would enlarge the maximum compatible set of the pool (True / False / None = not decided within the
    time limit or the pool is empty). Returns (rows in the order of ``xs``, summary)."""
    t0 = time.monotonic()
    adj = adjacency_masks(M, threshold) if len(pool) else []
    summary: dict[str, Any] = {"n_pool": len(pool), "n_reference": len(ref), "omega": None, "decided": 0, "undecided": 0}
    omega: int | None = None
    if len(pool):
        remaining = None if time_limit_s is None else max(0.0, time_limit_s - (time.monotonic() - t0))
        omega = max_clique_size(adj, remaining)
    summary["omega"] = omega
    rows: list[dict[str, Any]] = []
    cache: dict[int, bool | None] = {}
    deadline = None if time_limit_s is None else t0 + time_limit_s
    pool_l, ref_l = list(pool), list(ref)

    def check() -> None:
        if deadline is not None and time.monotonic() > deadline:
            raise DeadlineExceeded()

    for x in xs:
        vp = pi.values(x, pool_l) if pool_l else np.zeros(0)
        ok_p = vp <= threshold + PI.TOLERANCE
        mask = int(sum(1 << int(j) for j in np.flatnonzero(ok_p)))
        vr = pi.values(x, ref_l) if ref_l else np.zeros(0)
        ext_conflict = bool(pi.n_external and (pi.external_values(x) > threshold + PI.TOLERANCE).any())
        enl: bool | None
        if omega is None or not len(pool):
            enl = None
        elif ext_conflict:
            enl = False                                  # can never be selected next to the teammates' sequences
        elif mask.bit_count() < omega:
            enl = False
        elif mask in cache:
            enl = cache[mask]
        else:
            try:
                enl = has_clique(adj, mask, omega, check)
            except DeadlineExceeded:
                enl = None
            cache[mask] = enl
        summary["decided" if enl is not None else "undecided"] += 1
        rows.append({"n_compatible_reference": int((vr <= threshold + PI.TOLERANCE).sum()), "n_reference": len(ref_l),
                     "n_compatible_pool": int(ok_p.sum()), "n_pool": len(pool_l), "conflicts_external": ext_conflict, "enlarges_max_compatible_set": enl})
    return rows, summary

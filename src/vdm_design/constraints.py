"""Lazy finite-domain search over the immutable ligand placement bank.

The bank remains the complete candidate domain.  Scores change traversal order,
never membership.  Old sidechains at a jointly mutable site are conditional
obstacles: a collision requires that site to be replaced in the same proposal.
Only the resolved native mutation budget bounds the size of a combination.
"""
from __future__ import annotations

from collections import Counter, OrderedDict
from functools import lru_cache
import hashlib
import math
import random


class CompatibleSites:
    """Forward checking with lazy coordinates and sparse conflict memoization.

    ``pool.clash`` is the native geometry authority.  Its ``vacated_positions``
    argument removes old mutable sidechains provisionally; the returned displaced
    contacts become replacement constraints, rather than disappearing from the
    problem.  A final native whole-proposal check remains mandatory at dispatch.
    """

    def __init__(self, weighted, pool, ligand_chain, sequence):
        self.weighted = weighted
        self.pool = pool
        self.ligand_chain = ligand_chain
        self.sequence = sequence
        self.sites = frozenset(weighted.sites)
        self.counts = weighted.identity_counts
        self.stats = Counter()
        self.usage = None
        self.infeasible = OrderedDict()
        self.goal_order = None
        self.goal_evidence = None
        if getattr(weighted, "representatives", None):
            from .goal_order import GoalOrder
            self.goal_order = GoalOrder(weighted, pool)
        # Bounded caches accelerate revisits without making candidate availability
        # depend on the amount of available RAM.
        self.candidate = lru_cache(maxsize=4096)(self._candidate)
        self.compatible = lru_cache(maxsize=65536)(self._compatible)

    def close(self):
        self.candidate.cache_clear()
        self.compatible.cache_clear()
        self.infeasible.clear()

    def _candidate(self, path):
        row = self.weighted.materialize(path)
        reason, displaced = self.pool.clash(
            [row], self.ligand_chain, vacated_positions=self.sites
        )
        required = frozenset(other for _, other in displaced)
        self.stats["materialized_candidates"] += 1
        if reason is not None:
            self.stats[reason] += 1
        return row, required, reason is None

    def _compatible(self, left, right):
        a, _, _ = self.candidate(left)
        b, _, _ = self.candidate(right)
        reason, _ = self.pool.clash(
            [a, b], self.ligand_chain, vacated_positions=self.sites
        )
        self.stats["narrow_pair_checks"] += 1
        return reason is None

    def _allowed(self, path, selected, assigned_sites):
        row, needs, valid = self.candidate(path)
        if not valid:
            return None
        if not needs <= assigned_sites:
            self.stats["retained_sidechain_conflict"] += 1
            return None
        for other in selected.values():
            if not self.compatible(*sorted((path, other))):
                self.stats["new_sidechain_conflict"] += 1
                return None
        return needs

    def _geometry(self, assignment, rng):
        """Find any feasible geometry for this complete sequence assignment."""
        assigned_sites = frozenset(assignment)

        def search(selected, required):
            self.stats["geometry_nodes"] += 1
            remaining = assigned_sites - selected.keys()
            if not remaining:
                return [self.candidate(path)[0] for _, path in sorted(selected.items())]
            domain = (required - selected.keys()) or remaining
            pos = min(domain, key=lambda p: (self.counts[p, assignment[p]], p))
            for path in self.weighted.values(pos, assignment[pos], rng):
                needs = self._allowed(path, selected, assigned_sites)
                if needs is None:
                    continue
                chosen = {**selected, pos: path}
                pending = (required | needs) - chosen.keys()
                # A replaced old sidechain must have compatible support in its
                # chosen AA's entire conformational domain, including pair rescue.
                supported = True
                for site in sorted(pending, key=lambda p: self.counts[p, assignment[p]]):
                    if not any(self._allowed(value, chosen, assigned_sites) is not None
                               for value in self.weighted.values(site, assignment[site], rng)):
                        self.stats["unsupported_replacement"] += 1
                        supported = False
                        break
                if supported:
                    answer = search(chosen, required | needs)
                    if answer is not None:
                        return answer
            return None

        return search({}, frozenset())

    def draw_unique(self, rng, cap, seen, *, witnesses_only=False, edit_count=None):
        """Find an unseen sequence of the requested size (all sizes if omitted).

        A witness-only miss requests another page. On a complete bank the
        fallback tests every geometry of each unseen assignment in scope.
        """
        self.stats.clear()
        self.usage = Counter(pos for seq in seen for pos, (old, new) in
                             enumerate(zip(self.sequence, seq)) if old != new)
        self.goal_evidence = None
        if edit_count is None:
            sizes = list(range(1, min(cap, len(self.sites)) + 1))
            rng.shuffle(sizes)
        elif 1 <= edit_count <= min(cap, len(self.sites)):
            sizes = [edit_count]
        else:
            return None
        if self.goal_order is not None:
            for size in sizes:
                witness = self.goal_order.draw(self, rng, size, seen)
                if witness is not None:
                    rows, self.goal_evidence = witness
                    self.stats["prioritized_goal_witness"] += 1
                    return rows
        if witnesses_only:
            return None
        priorities = {pos: rng.random() for pos in sorted(self.sites)}
        positions = sorted(self.sites, key=lambda p: (self.usage[p], priorities[p], p))
        identities = {}
        for pos in positions:
            # Exponential races give a weighted permutation without replacement;
            # max-score priors do not reward geometrical duplicates as sequences.
            identities[pos] = sorted(sorted(self.weighted.identities[pos]), key=lambda aa:
                -math.log(max(rng.random(), 1e-300)) / self.weighted.identity_weights[pos, aa])
        draw_seed = rng.getrandbits(64)

        def search(selected, start, size):
            self.stats["sequence_nodes"] += 1
            if len(selected) == size:
                edited = list(self.sequence)
                for pos, aa in selected.items():
                    edited[pos] = aa
                sequence = "".join(edited)
                if sequence in seen:
                    self.stats["duplicate_sequence"] += 1
                    return None
                if sequence in self.infeasible:
                    self.infeasible.move_to_end(sequence)
                    self.stats["infeasible_sequence_cache_hit"] += 1
                    return None
                # Derived cache hits cannot change the caller RNG or subsequent
                # sequence order, including after recovery with empty caches.
                seed = hashlib.sha256(f"{draw_seed}:{sequence}".encode()).digest()
                answer = self._geometry(selected, random.Random(seed))
                if answer is None:
                    self.infeasible[sequence] = None
                    if len(self.infeasible) > 4096:
                        self.infeasible.popitem(last=False)
                return answer
            last = len(positions) - (size - len(selected)) + 1
            for index in range(start, last):
                pos = positions[index]
                for aa in identities[pos]:
                    if aa == self.sequence[pos]:
                        continue
                    answer = search({**selected, pos: aa}, index + 1, size)
                    if answer is not None:
                        return answer
            return None

        for size in sizes:
            answer = search({}, 0, size)
            if answer is not None:
                return answer
        return None

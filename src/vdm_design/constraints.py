"""Lazy finite-domain search over the immutable ligand placement bank.

The bank remains the complete source domain. Scores change traversal order;
the explicit whole-pose admission predicate determines output eligibility.
Old sidechains at a jointly mutable site are conditional
obstacles: a collision requires that site to be replaced in the same proposal.
Only the resolved native mutation budget bounds the size of a combination.
"""
from __future__ import annotations

from collections import Counter, OrderedDict
from collections.abc import MutableMapping
from functools import lru_cache
from itertools import chain, combinations, islice, product
import hashlib
import math
import random
import time

from .bank import is_goal_only


MAX_LOCAL_ATTEMPTS = 48
MAX_WITNESSES = 16


class DrawBudget:
    """Bounded per-draw admission and wall-clock budget shared across stages and edit counts."""

    def __init__(self, *, max_admissions: int | None = None, max_seconds: float | None = None,
                 started: float | None = None):
        self.max_admissions = max_admissions
        self.max_seconds = max_seconds
        self.started = time.perf_counter() if started is None else started
        self.attempted = 0
        self.capped = False
        self.cap_reason: str | None = None
        self._scope_admission_limit: int | None = None
        self._scope_deadline: float | None = None

    def set_scope(self, *, max_admissions: int | None = None, max_seconds: float | None = None):
        self._scope_admission_limit = (
            None if max_admissions is None else self.attempted + max_admissions
        )
        self._scope_deadline = (
            None if max_seconds is None else time.perf_counter() + max_seconds
        )

    def clear_scope(self):
        self._scope_admission_limit = None
        self._scope_deadline = None

    def remaining_admissions(self) -> int | None:
        if self.max_admissions is None:
            return None
        return max(0, self.max_admissions - self.attempted)

    def remaining_seconds(self) -> float | None:
        if self.max_seconds is None:
            return None
        return max(0.0, self.max_seconds - (time.perf_counter() - self.started))

    def draw_exhausted(self) -> bool:
        if self.max_admissions is not None and self.attempted >= self.max_admissions:
            self.capped = True
            self.cap_reason = self.cap_reason or "max_admissions_per_draw"
            return True
        if self.max_seconds is not None and (time.perf_counter() - self.started) >= self.max_seconds:
            self.capped = True
            self.cap_reason = self.cap_reason or "max_draw_seconds"
            return True
        return False

    def exhausted(self) -> bool:
        if self.draw_exhausted():
            return True
        if self._scope_admission_limit is not None and self.attempted >= self._scope_admission_limit:
            self.capped = True
            self.cap_reason = self.cap_reason or "max_admissions_per_draw"
            return True
        if self._scope_deadline is not None and time.perf_counter() >= self._scope_deadline:
            self.capped = True
            self.cap_reason = self.cap_reason or "max_draw_seconds"
            return True
        return False

    def record_attempts(self, count: int = 1):
        if count > 0:
            self.attempted += count


class CompatibleSites:
    """Forward checking with lazy coordinates and sparse conflict memoization.

    ``pool.clash`` is the native geometry authority.  Its ``vacated_positions``
    argument removes old mutable sidechains provisionally; the returned displaced
    contacts become replacement constraints, rather than disappearing from the
    problem.  A final native whole-proposal check remains mandatory at dispatch.
    """

    def __init__(self, weighted, pool, ligand_chain, sequence, *, admission=None):
        self.weighted = weighted
        self.pool = pool
        self.ligand_chain = ligand_chain
        self.sequence = sequence
        self.sites = frozenset(weighted.sites)
        self.counts = weighted.identity_counts
        self.stats = Counter()
        self.usage = None
        self.infeasible = OrderedDict()
        self._truncated_sequences = set()
        self._rejection_counts = OrderedDict()
        self._active_rejection_counts = None
        self.goal_order = None
        self.goal_evidence = None
        self.admission = admission
        self.validation_evidence = None
        self.last_rejection = None
        self.draw_budget = None
        self._active_draw_budget = None
        goal_reference = getattr(getattr(weighted, "bank", None), "metadata", {}).get("goal_reference", {})
        if getattr(weighted, "representatives", None) or goal_reference.get("context"):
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

    @property
    def rejection_counts(self):
        if self._active_rejection_counts is not None:
            return self._active_rejection_counts
        return self._rejection_counts

    def _record_rejection(self, rows):
        # A failed multi-site combination does not mean every constituent
        # single-site placement is invalid; avoid poisoning edit_count=1 fallback.
        if len(rows) > 1:
            return
        counts = self.rejection_counts
        for placement, *_ in rows:
            # Compact placement_path is a bank URI. The stable path in the
            # provenance is the key used by plans across page expansions.
            path = (placement.get("source_provenance") or {}).get("placement")
            path = path or placement.get("placement_path") or placement.get("path")
            keys = [("identity", placement["position"], placement["to"])]
            if path is not None:
                keys.append(("path", path))
            for key in keys:
                counts[key] = counts.pop(key, 0) + 1
        while len(counts) > 2048:
            counts.pop(next(iter(counts)))

    def _budget(self):
        return self._active_draw_budget if self._active_draw_budget is not None else self.draw_budget

    def _budget_exhausted(self):
        budget = self._budget()
        return budget is not None and budget.exhausted()

    def accept(self, rows, witness=None, *, exhaustive=False):
        """Apply one final predicate to goal search and complete fallback alike.

        Rejection belongs to this geometry and goal claim. It must not reserve
        the sequence, since a different conformer can still realize the goal.
        """
        if self.admission is None:
            return True  # The geometry-only kernel remains usable as an oracle.
        self.last_rejection = None
        budget = self._budget()
        if budget is not None and budget.exhausted():
            self.stats["interaction_budget_capped"] += 1
            return False
        witnesses = (witness,)
        if self.goal_order is not None:
            alternatives = self.goal_order.witnesses_for(rows)
            witnesses = alternatives if witness is None else chain((witness,), alternatives)
        attempted = False
        # Bound generation on speculative pages and whenever a draw budget is active.
        if not exhaustive or budget is not None:
            witnesses = islice(witnesses, MAX_WITNESSES)
        generated = 0
        admission_engine = getattr(self.admission, "engine", None)
        validation_stats = getattr(admission_engine, "validation_stats", None)
        native_counted = 0
        for generated, evidence in enumerate(witnesses, 1):
            if budget is not None and budget.exhausted():
                self.stats["interaction_budget_capped"] += 1
                break
            if generated > 1 and witness is not None:
                from .interaction_contract import same_goal_intent
                if not same_goal_intent(witness, evidence, rows=rows, context=self.goal_order.context):
                    continue
            attempted = True
            self.stats["interaction_checks"] += 1
            native_before = (validation_stats.get("native_observations", 0)
                             if validation_stats is not None else None)
            result = self.admission(rows, evidence)
            if budget is not None:
                if native_before is not None:
                    delta = validation_stats.get("native_observations", 0) - native_before
                    if delta > 0:
                        budget.record_attempts(delta)
                        native_counted += delta
                else:
                    budget.record_attempts(1)
                    native_counted += 1
            if result.get("accepted") is True:
                if budget is not None and native_counted == 0:
                    budget.record_attempts(1)
                self.goal_evidence = evidence
                self.validation_evidence = result
                self.stats["interaction_accepted"] += 1
                return True
            self.last_rejection = result
            self.stats["interaction_rejected"] += 1
            self.stats["interaction_" + str(result.get("reason", "unconfirmed"))] += 1
        if budget is not None and attempted and native_counted == 0:
            budget.record_attempts(1)
        if not exhaustive and generated == MAX_WITNESSES:
            # Avoid generating a further cover just to detect exhaustion.
            self.stats["interaction_witness_cap_hits"] += 1
            edited = list(self.sequence)
            for placement, *_ in rows:
                edited[placement["position"]] = placement["to"]
            self._truncated_sequences.add("".join(edited))
        if not attempted:
            self.stats["interaction_missing_goal_evidence"] += 1
        self._record_rejection(rows)
        return False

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

    def _geometry(self, assignment, rng, *, local=False):
        """Find any feasible geometry for this complete sequence assignment."""
        assigned_sites = frozenset(assignment)
        probes_left = MAX_LOCAL_ATTEMPTS * max(1, len(assignment))

        def values(pos):
            nonlocal probes_left
            aa = assignment[pos]
            paths = self.weighted.values(pos, aa, rng)
            if not local:
                yield from paths
                return
            counts = self.rejection_counts
            limit = min(probes_left, MAX_LOCAL_ATTEMPTS - self.stats["in_page_local_fallback_attempts"])
            candidates = list(islice(paths, limit))
            # Reserve the last probe for a secondary conformer on mixed
            # identities. Skip direct paths lazily, without loading coordinates.
            direct = getattr(self.weighted, "direct_paths", {})
            tier = direct.get((pos, aa), ()) if isinstance(direct, dict) else direct
            if (limit > 1 and len(candidates) == limit and tier
                    and (not isinstance(direct, dict) or len(tier) < self.counts[pos, aa])
                    and all(path in tier for path in candidates)):
                secondary = next((path for path in paths if path not in tier), None)
                if secondary is not None:
                    worst = max(range(limit), key=lambda i: (counts.get(("path", candidates[i]), 0), i))
                    candidates[worst] = secondary
            for path in sorted(candidates, key=lambda path: (
                    is_goal_only(self.weighted, pos, aa, path), counts.get(("path", path), 0))):
                if not probes_left or self.stats["in_page_local_fallback_attempts"] >= MAX_LOCAL_ATTEMPTS:
                    return
                probes_left -= 1
                yield path

        def search(selected, required):
            if self._budget_exhausted():
                return None
            self.stats["geometry_nodes"] += 1
            remaining = assigned_sites - selected.keys()
            if not remaining:
                rows = [self.candidate(path)[0] for _, path in sorted(selected.items())]
                if local:
                    self.stats["in_page_local_fallback_attempts"] += 1
                return rows if self.accept(rows, exhaustive=not local) else None
            domain = (required - selected.keys()) or remaining
            pos = min(domain, key=lambda p: (self.counts[p, assignment[p]], p))
            for path in values(pos):
                if self._budget_exhausted():
                    return None
                needs = self._allowed(path, selected, assigned_sites)
                if needs is None:
                    continue
                chosen = {**selected, pos: path}
                pending = (required | needs) - chosen.keys()
                # A replaced old sidechain must have compatible support in its
                # chosen AA's entire conformational domain, including pair rescue.
                supported = True
                for site in sorted(pending, key=lambda p: self.counts[p, assignment[p]]):
                    if self._budget_exhausted():
                        return None
                    if not any(self._allowed(value, chosen, assigned_sites) is not None
                               for value in values(site)):
                        self.stats["unsupported_replacement"] += 1
                        supported = False
                        break
                if supported:
                    answer = search(chosen, required | needs)
                    if answer is not None:
                        return answer
            return None

        return search({}, frozenset())

    def _local_fallback(self, sizes, seen, rng):
        """Try a finite page prefix without caching any infeasibility."""
        counts = self.rejection_counts
        direct = getattr(self.weighted, "direct_paths", {})

        def priority(identity):
            pos, aa = identity
            has_direct = direct.get(identity) if isinstance(direct, dict) else direct
            return (not has_direct, counts.get(("identity", pos, aa), 0), self.usage[pos], rng.random())

        ranked = sorted((key for key in sorted(self.counts) if key[1] != self.sequence[key[0]]), key=priority)
        identities = {}
        for pos, aa in ranked:
            identities.setdefault(pos, []).append(aa)

        def assignments():
            for size in sizes:
                if size == 1:
                    for pos, aa in ranked:
                        yield {pos: aa}
                    continue
                for sites in combinations(identities, size):
                    for aas in product(*(identities[pos] for pos in sites)):
                        yield dict(zip(sites, aas))

        for assignment in islice(assignments(), MAX_LOCAL_ATTEMPTS):
            if self.stats["in_page_local_fallback_attempts"] >= MAX_LOCAL_ATTEMPTS or self._budget_exhausted():
                break
            sequence = list(self.sequence)
            for pos, aa in assignment.items():
                sequence[pos] = aa
            if "".join(sequence) in seen:
                continue
            rows = self._geometry(assignment, rng, local=True)
            if rows is not None:
                self.stats["in_page_local_fallback_hits"] += 1
                return rows
        return None

    def draw_unique(self, rng, max_edits, seen, *, witnesses_only=False, edit_count=None,
                    rejection_counts=None, allow_local_fallback: bool = True, draw_budget=None):
        """Find an unseen sequence of the requested size (all sizes if omitted).

        A witness-only miss requests another page. On a complete bank the
        fallback tests every geometry of each unseen assignment in scope.
        """
        previous = self._active_rejection_counts
        previous_budget = self._active_draw_budget
        if rejection_counts is None:
            self._active_rejection_counts = OrderedDict()
        elif isinstance(rejection_counts, MutableMapping):
            self._active_rejection_counts = rejection_counts
        else:
            self._active_rejection_counts = OrderedDict(rejection_counts)
        if draw_budget is not None:
            self._active_draw_budget = draw_budget
        try:
            return self._draw_unique(rng, max_edits, seen, witnesses_only, edit_count, allow_local_fallback)
        finally:
            self._active_rejection_counts = previous
            self._active_draw_budget = previous_budget

    def _draw_unique(self, rng, cap, seen, witnesses_only, edit_count, allow_local_fallback):
        self.stats.clear()
        self._truncated_sequences.clear()
        self.usage = Counter(pos for seq in seen for pos, (old, new) in
                             enumerate(zip(self.sequence, seq)) if old != new)
        self.goal_evidence = None
        self.validation_evidence = None
        if self._budget_exhausted():
            return None
        if edit_count is None:
            sizes = list(range(1, min(cap, len(self.sites)) + 1))
            rng.shuffle(sizes)
        elif 1 <= edit_count <= min(cap, len(self.sites)):
            sizes = [edit_count]
        else:
            return None
        if self.goal_order is not None:
            for size in sizes:
                if self._budget_exhausted():
                    return None
                witness = self.goal_order.draw(self, rng, size, seen)
                if witness is not None:
                    rows, self.goal_evidence = witness
                    self.stats["prioritized_goal_witness"] += 1
                    return rows
        if witnesses_only:
            if self._budget_exhausted():
                return None
            if allow_local_fallback and self.admission is not None and self.goal_order is not None:
                return self._local_fallback(sizes, seen, rng)
            return None
        if self._budget_exhausted():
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
            if self._budget_exhausted():
                return None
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
                if answer is None and sequence not in self._truncated_sequences and not self._budget_exhausted():
                    self.infeasible[sequence] = None
                    if len(self.infeasible) > 4096:
                        self.infeasible.popitem(last=False)
                return answer
            last = len(positions) - (size - len(selected)) + 1
            for index in range(start, last):
                if self._budget_exhausted():
                    return None
                pos = positions[index]
                for aa in identities[pos]:
                    if self._budget_exhausted():
                        return None
                    if aa == self.sequence[pos]:
                        continue
                    answer = search({**selected, pos: aa}, index + 1, size)
                    if answer is not None:
                        return answer
            return None

        # Complete-domain search memoizes infeasible sequences and skips
        # re-evaluating them on cache hits. Isolate rejection feedback so warm
        # and cold infeasible caches leave caller rejection_counts identical.
        caller_rejections = self._active_rejection_counts
        self._active_rejection_counts = OrderedDict()
        try:
            for size in sizes:
                if self._budget_exhausted():
                    return None
                answer = search({}, 0, size)
                if answer is not None:
                    return answer
            return None
        finally:
            self._active_rejection_counts = caller_rejections

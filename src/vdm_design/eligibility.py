"""Request-local eligibility using the existing native clash predicate.

The immutable bank and its provenance remain intact.  This view removes only
placements that cannot occur in any proposal within the current page, parent,
mask and edit-budget ceiling.  It does not certify interactions or enumerate
joint conformations; the final native whole-proposal check is still required.
"""
from __future__ import annotations

from collections import Counter, OrderedDict
from time import perf_counter

import numpy as np


class EligibleSites:
    """Filter a ``WeightedSites`` domain without deleting alternative conformers.

    ``bank`` and ``db`` still expose the original immutable source.  Consumers
    that read coordinates with their own SQL must apply ``allows(path)``.
    ``count`` deliberately retains the original bank-count meaning; use
    ``eligible_count`` for this request's remaining placements.

    The budget is the proposal's maximum edit count, not a sampled exact edit
    count.  An empty partial-page view is not evidence of global exhaustion.
    Pure eligibility facts are cached on the current physical parent pool;
    no database handles or random state are cached.  Closing this view closes
    the wrapped WeightedSites connection.
    """

    def __init__(self, weighted, pool, ligand_chain, *, edit_budget):
        if type(edit_budget) is not int or edit_budget < 1:
            raise ValueError("Eligibility requires a positive integer edit budget")
        started = perf_counter()
        self.weighted = weighted
        self.bank, self.db = weighted.bank, weighted.db
        self.count = weighted.count
        self.rotamer_policy = getattr(weighted, "rotamer_policy", "random")
        self.edit_budget = edit_budget
        sites = frozenset(weighted.sites)
        cache = self._pool_cache(pool)
        cache_key = (str(self.bank.path), tuple(sorted(sites)),
                     tuple(sorted(weighted.identity_counts.items())),
                     ligand_chain, edit_budget)
        facts = cache.get(cache_key)
        cache_hit = facts is not None
        scan_seconds = 0.
        if facts is None:
            scan_started = perf_counter()
            facts = self._scan(pool, ligand_chain, sites)
            scan_seconds = perf_counter() - scan_started
            cache[cache_key] = facts
            if len(cache) > 4:
                cache.popitem(last=False)
        cache.move_to_end(cache_key)
        allowed, identity_counts, counts, reasons = facts
        self._allowed = allowed
        self.eligible_count = len(self._allowed)
        self.identity_counts = dict(identity_counts)
        self.identities = {}
        self.identity_weights = {}
        self.sites = {}
        for pos, aa in self.identity_counts:
            self.identities.setdefault(pos, set()).add(aa)
            weight = weighted.identity_weights[pos, aa]
            self.identity_weights[pos, aa] = weight
            self.sites[pos] = self.sites.get(pos, 0.) + weight
        self.representatives = [entry for entry in getattr(weighted, "representatives", ())
                                if self.allows(entry[4])]
        self.preferred_paths = {
            identity: {path: None for path in paths if self.allows(path)}
            for identity, paths in getattr(weighted, "preferred_paths", {}).items()
            if identity in self.identity_counts
        }
        self.eligibility_stats = {
            **dict(counts),
            "eligible_placements": self.eligible_count,
            "eligible_site_aa_identities": len(self.identity_counts),
            "eligible_sites": len(self.sites),
            "edit_budget": edit_budget,
            "clash_reasons": dict(reasons),
            "cache_hit": int(cache_hit),
            "native_clash_calls": 0 if cache_hit else dict(counts)["input_placements"],
            "scan_seconds": scan_seconds,
            "elapsed_seconds": perf_counter() - started,
        }

    @staticmethod
    def _pool_cache(pool):
        # The engine constructs a new pool for a new physical parent.  Also
        # invalidate if a caller explicitly changes its identity or replaces
        # its immutable environment/tree; in-place coordinate edits are outside
        # the native parent-pool contract.
        frame = (getattr(pool, "identity", None),
                 id(getattr(pool, "environment", None)), id(getattr(pool, "tree", None)))
        cached = getattr(pool, "_vdm_eligibility_cache", None)
        if cached is None or cached[0] != frame:
            cached = (frame, OrderedDict())
            pool._vdm_eligibility_cache = cached
        return cached[1]

    def _scan(self, pool, ligand_chain, sites):
        stats = Counter()
        reasons = Counter()
        surviving = {}

        for path, row in self._coordinate_rows():
            stats["input_placements"] += 1
            reason, displaced = pool.clash(
                [row], ligand_chain, vacated_positions=sites
            )
            if reason is not None:
                stats["fixed_context_clash"] += 1
                reasons[reason] += 1
                continue
            needs = frozenset(other for _, other in displaced)
            if 1 + len(needs) > self.edit_budget:
                stats["edit_budget_rejected"] += 1
                continue
            p = row[0]
            surviving[path] = (p["position"], p["to"], needs)

        # If a required replacement site has no remaining conformer, any state
        # depending on it is impossible as well.  Iterate to the fixed point;
        # this makes the view agree with the domain the native search can use.
        while surviving:
            available_sites = {pos for pos, _, _ in surviving.values()}
            remove = [path for path, (_, _, needs) in surviving.items()
                      if not needs <= available_sites]
            if not remove:
                break
            stats["unavailable_dependency_rejected"] += len(remove)
            for path in remove:
                del surviving[path]

        identity_counts = Counter(
            (pos, aa) for pos, aa, _ in surviving.values()
        )
        counts = {
            "input_placements": stats["input_placements"],
            "fixed_context_clash": stats["fixed_context_clash"],
            "edit_budget_rejected": stats["edit_budget_rejected"],
            "unavailable_dependency_rejected": stats["unavailable_dependency_rejected"],
            "conditional_placements": sum(bool(needs) for _, _, needs in surviving.values()),
        }
        # Cache immutable values only.  Each view recreates its public mutable
        # metadata, so telemetry or caller edits cannot corrupt later views.
        return (frozenset(surviving), tuple(sorted(identity_counts.items())),
                tuple(sorted(counts.items())), tuple(sorted(reasons.items())))

    def _coordinate_rows(self):
        """Scan compact coordinates without loading source-record JSON."""
        if self.bank.compact:
            for path, pos, aa, blob in self.db.execute(
                    "SELECT path,pos,aa,coords FROM placements"):
                if (pos, aa) not in self.weighted.identity_counts:
                    continue
                names, radii = self.bank.atom_types[aa]
                coords = np.frombuffer(blob, dtype="<f8").reshape(-1, 3)
                if len(coords) != len(names) or len(radii) != len(names):
                    raise ValueError("Compact vdM atom dictionary and coordinate lengths differ")
                yield path, ({"position": pos, "to": aa}, names, coords, radii)
        else:
            for path, pos, aa in self.db.execute("SELECT path,pos,aa FROM placements"):
                if (pos, aa) in self.weighted.identity_counts:
                    yield path, self.weighted.materialize(path)

    def allows(self, path):
        return path in self._allowed

    def values(self, pos, aa, rng):
        """Preserve the source traversal order and every eligible conformer."""
        if (pos, aa) not in self.identity_counts:
            return
        for path in self.weighted.values(pos, aa, rng):
            if self.allows(path):
                yield path

    def materialize(self, path):
        if not self.allows(path):
            raise KeyError(f"Placement is not eligible for this request: {path}")
        return self.weighted.materialize(path)

    def space_size(self, cap):
        """Count remaining sequence assignments, not compatible proposals."""
        counts = [1] + [0] * cap
        for aas in self.identities.values():
            for n in range(cap, 0, -1):
                counts[n] += counts[n - 1] * len(aas)
        return sum(counts[1:])

    def close(self):
        self.weighted.close()

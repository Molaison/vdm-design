"""Request-local eligibility using the existing native clash predicate.

The immutable bank and its provenance remain intact.  This view removes only
placements that cannot occur in any proposal within the current page, parent,
mask and edit-budget ceiling.  It does not certify interactions or enumerate
joint conformations; the final native whole-proposal check is still required.
"""
from __future__ import annotations

from collections import Counter, OrderedDict, defaultdict
import math
from time import perf_counter

import numpy as np

from .tier1_field import W_REP, W_ROT

# Tier-1 severe-outlier pruning ceilings (WT-subtracted REU).
# Applied only to unconditional placements (needs == empty) for total/prot terms
# and to ligand interface terms for conditional placements, always with a
# per-site safety fallback so no clash-eligible site is ever emptied.
_TIER1_MAX_UNCOND_TOTAL = 6.0
_TIER1_MAX_UNCOND_REP = 4.0
_TIER1_MAX_IFACE = 3.0
_TIER1_MAX_LIG_REP = 3.5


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

    def __init__(
        self,
        weighted,
        pool,
        ligand_chain,
        *,
        edit_budget,
        tier1_prescreen=None,
        tier1_temperature=1.5,
        tier1_top_k_per_site_aa=8,
        tier1_prune=True,
    ):
        if type(edit_budget) is not int or edit_budget < 1:
            raise ValueError("Eligibility requires a positive integer edit budget")
        started = perf_counter()
        self.weighted = weighted
        self.bank, self.db = weighted.bank, weighted.db
        self.count = weighted.count
        self.rotamer_policy = getattr(weighted, "rotamer_policy", "random")
        self.edit_budget = edit_budget
        tier1_field = getattr(pool, "tier1_field", None)
        use_tier1 = (
            (tier1_field is not None)
            if tier1_prescreen is None
            else (bool(tier1_prescreen) and tier1_field is not None)
        )
        self.tier1_prescreen = use_tier1
        self.tier1_temperature = float(tier1_temperature)
        self.tier1_top_k_per_site_aa = (
            None if (tier1_top_k_per_site_aa is None or tier1_top_k_per_site_aa <= 0)
            else int(tier1_top_k_per_site_aa)
        )
        self.tier1_prune = bool(tier1_prune)
        has_goal_eligible = getattr(weighted, "_has_goal_eligible", None)
        if has_goal_eligible is None:
            has_goal_eligible = any(
                row[1] == "goal_eligible"
                for row in self.db.execute("PRAGMA table_info(placement_data)")
            )
        self._has_goal_eligible = bool(has_goal_eligible)
        sites = frozenset(weighted.sites)
        frame, cache = self._pool_cache(pool)
        tier1_key = (
            (True, round(self.tier1_temperature, 6), self.tier1_top_k_per_site_aa, self.tier1_prune, id(tier1_field))
            if use_tier1
            else (False,)
        )
        cache_key = (str(self.bank.path), tuple(sorted(sites)),
                     tuple(sorted(weighted.identity_counts.items())),
                     ligand_chain, edit_budget, tier1_key)
        self.eligibility_frame = (frame, cache_key)
        facts = cache.get(cache_key)
        cache_hit = facts is not None
        scan_seconds = 0.
        if facts is None:
            scan_started = perf_counter()
            facts = self._scan(
                pool,
                ligand_chain,
                sites,
                tier1_field=tier1_field if use_tier1 else None,
                tier1_temperature=self.tier1_temperature,
                tier1_top_k=self.tier1_top_k_per_site_aa,
                tier1_prune=self.tier1_prune,
            )
            scan_seconds = perf_counter() - scan_started
            cache[cache_key] = facts
            if len(cache) > 4:
                cache.popitem(last=False)
        cache.move_to_end(cache_key)
        (
            allowed,
            identity_counts,
            counts,
            reasons,
            tier1_weights_tuple,
            tier1_ranked_tuple,
            tier1_scores_tuple,
        ) = facts
        self._allowed = allowed
        self.eligible_count = len(self._allowed)
        self.identity_counts = dict(identity_counts)
        self.tier1_scores = dict(tier1_scores_tuple)
        self.tier1_ranked_paths = dict(tier1_ranked_tuple)
        tier1_weights = dict(tier1_weights_tuple)
        self.identities = {}
        self.identity_weights = {}
        self.sites = {}
        for pos, aa in self.identity_counts:
            self.identities.setdefault(pos, set()).add(aa)
            base_weight = weighted.identity_weights[pos, aa]
            weight = base_weight * tier1_weights.get((pos, aa), 1.0)
            self.identity_weights[pos, aa] = weight
            self.sites[pos] = self.sites.get(pos, 0.) + weight
        self.representatives = [entry for entry in getattr(weighted, "representatives", ())
                                if self.allows(entry[4])]
        self.polar_representatives = [entry for entry in self.representatives if entry[2] == "polar"]
        self.removal_representatives = [entry for entry in self.representatives if entry[2] == "removal"]
        self.direct_paths = {
            identity: {path: None for path in paths if self.allows(path)}
            for identity, paths in getattr(weighted, "direct_paths", {}).items()
            if identity in self.identity_counts
        }
        self.direct_paths = {k: v for k, v in self.direct_paths.items() if v}
        self.direct_vdm_paths = self.direct_paths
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
            "tier1_prescreen": int(use_tier1),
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
            # A fresh token also prevents stale goal hits if an older frame
            # recurs after its environment and tree have been released.
            cached = (frame, object(), OrderedDict())
            pool._vdm_eligibility_cache = cached
        return cached[1], cached[2]

    def _scan(
        self,
        pool,
        ligand_chain,
        sites,
        *,
        tier1_field=None,
        tier1_temperature=1.5,
        tier1_top_k=8,
        tier1_prune=True,
    ):
        stats = Counter()
        reasons = Counter()
        surviving = {}
        surviving_geom = {} if tier1_field is not None else None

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
            if surviving_geom is not None:
                surviving_geom[path] = (tuple(row[1]), row[2])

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
                if surviving_geom is not None:
                    surviving_geom.pop(path, None)

        tier1_weights_tuple = ()
        tier1_ranked_tuple = ()
        tier1_scores_tuple = ()
        tier1_score_seconds = 0.0

        if tier1_field is not None and surviving:
            t1_started = perf_counter()
            ordered_paths = sorted(surviving.keys())
            score_rows = [
                (i, surviving[path][0], surviving[path][1], surviving_geom[path][0], surviving_geom[path][1])
                for i, path in enumerate(ordered_paths)
            ]
            t1 = tier1_field.score_rows(score_rows, subtract_wt=True, use_ua_rep=True)
            tier1_score_seconds = perf_counter() - t1_started
            stats["tier1_scored_placements"] = len(ordered_paths)

            e_rank_by_path = {}
            e_iface_by_path = {}
            e_total_by_path = {}
            by_site_all = defaultdict(list)
            kept_after_outlier = {}

            for i, path in enumerate(ordered_paths):
                pos, aa, needs = surviving[path]
                e_iface = float(t1.e_iface[i])
                e_total = float(t1.e_total[i])
                lig_rep_w = float(W_REP * t1.lig_rep[i])
                tot_rep_w = float(W_REP * (t1.lig_rep[i] + t1.prot_rep[i]))
                rot_w = float(W_ROT * t1.rot[i])
                if needs:
                    # Conditional placements displace another mutable site's old sidechain,
                    # so protein-sidechain prot_rep reflects the to-be-vacated WT atoms.
                    e_eff = e_iface + 0.5 * rot_w
                    is_outlier = (e_iface > _TIER1_MAX_IFACE) or (lig_rep_w > _TIER1_MAX_LIG_REP)
                else:
                    e_eff = float(t1.e_rank[i])
                    is_outlier = (
                        (e_total > _TIER1_MAX_UNCOND_TOTAL)
                        or (tot_rep_w > _TIER1_MAX_UNCOND_REP)
                        or (e_iface > _TIER1_MAX_IFACE)
                    )
                e_rank_by_path[path] = e_eff
                e_iface_by_path[path] = e_iface
                e_total_by_path[path] = e_total
                by_site_all[pos].append((e_eff, path))
                if (not tier1_prune) or (not is_outlier):
                    kept_after_outlier[path] = surviving[path]

            # Safety fallback: never empty a site that had clash-eligible placements.
            sites_after = {pos for pos, _, _ in kept_after_outlier.values()}
            fallback_cap = tier1_top_k if (tier1_top_k is not None and tier1_top_k > 0) else 8
            for pos, candidates in by_site_all.items():
                if pos not in sites_after:
                    candidates.sort()
                    for _, path in candidates[:max(1, min(fallback_cap, len(candidates)))]:
                        kept_after_outlier[path] = surviving[path]

            stats["tier1_outlier_pruned"] = len(surviving) - len(kept_after_outlier)
            surviving = kept_after_outlier

            # Per-(pos, aa) Tier-1 energy ranking and optional top-K truncation.
            # Truncate unconditional and conditional pools separately so conditional
            # placements at b>=2 cannot evict valid unconditional placements.
            by_identity_bucket = defaultdict(list)
            for path, (pos, aa, needs) in surviving.items():
                by_identity_bucket[(pos, aa, bool(needs))].append((e_rank_by_path[path], path))

            kept_after_topk = {}
            merged_by_identity = defaultdict(list)
            for (pos, aa, _is_cond), items in by_identity_bucket.items():
                items.sort()
                selected = items[:tier1_top_k] if (tier1_top_k is not None and tier1_top_k > 0) else items
                for score, path in selected:
                    kept_after_topk[path] = surviving[path]
                    merged_by_identity[(pos, aa)].append((score, path))

            ranked_paths = {}
            for identity, items in merged_by_identity.items():
                items.sort()
                ranked_paths[identity] = tuple(path for _, path in items)

            stats["tier1_topk_pruned"] = len(surviving) - len(kept_after_topk)
            surviving = kept_after_topk

            # Re-verify dependency closure after Tier-1 pruning.
            while surviving:
                available_sites = {pos for pos, _, _ in surviving.values()}
                remove = [path for path, (_, _, needs) in surviving.items()
                          if not needs <= available_sites]
                if not remove:
                    break
                stats["unavailable_dependency_rejected"] += len(remove)
                for path in remove:
                    del surviving[path]

            # Rebuild ranked_paths and compute Boltzmann (pos, aa) identity weights.
            final_by_identity = defaultdict(list)
            for identity, paths in ranked_paths.items():
                live = tuple(p for p in paths if p in surviving)
                if live:
                    final_by_identity[identity] = live

            tau = max(float(tier1_temperature), 1e-3)
            best_by_identity = {
                identity: min(e_rank_by_path[p] for p in paths)
                for identity, paths in final_by_identity.items()
            }
            site_min = {}
            for (pos, _aa), best_e in best_by_identity.items():
                prev = site_min.get(pos)
                if prev is None or best_e < prev:
                    site_min[pos] = best_e
            tier1_weights = {
                (pos, aa): math.exp(max(-30.0, -(best_e - site_min[pos]) / tau))
                for (pos, aa), best_e in best_by_identity.items()
            }
            tier1_weights_tuple = tuple(sorted(tier1_weights.items()))
            tier1_ranked_tuple = tuple(sorted(final_by_identity.items()))
            tier1_scores_tuple = tuple(
                sorted(
                    (path, (e_rank_by_path[path], e_iface_by_path[path], e_total_by_path[path]))
                    for path in surviving
                )
            )

        identity_counts = Counter(
            (pos, aa) for pos, aa, _ in surviving.values()
        )
        counts = {
            "input_placements": stats["input_placements"],
            "fixed_context_clash": stats["fixed_context_clash"],
            "edit_budget_rejected": stats["edit_budget_rejected"],
            "unavailable_dependency_rejected": stats["unavailable_dependency_rejected"],
            "conditional_placements": sum(bool(needs) for _, _, needs in surviving.values()),
            "tier1_scored_placements": stats["tier1_scored_placements"],
            "tier1_outlier_pruned": stats["tier1_outlier_pruned"],
            "tier1_topk_pruned": stats["tier1_topk_pruned"],
            "tier1_score_seconds": tier1_score_seconds,
        }
        # Cache immutable values only.  Each view recreates its public mutable
        # metadata, so telemetry or caller edits cannot corrupt later views.
        return (
            frozenset(surviving),
            tuple(sorted(identity_counts.items())),
            tuple(sorted(counts.items())),
            tuple(sorted(reasons.items())),
            tier1_weights_tuple,
            tier1_ranked_tuple,
            tier1_scores_tuple,
        )

    def _coordinate_rows(self):
        """Scan compact coordinates without loading source-record JSON."""
        source = "placement_data WHERE goal_eligible=1" if self._has_goal_eligible else "placements"
        if self.bank.compact:
            for path, pos, aa, blob in self.db.execute(
                    f"SELECT path,pos,aa,coords FROM {source}"):
                if (pos, aa) not in self.weighted.identity_counts:
                    continue
                names, radii = self.bank.atom_types[aa]
                coords = np.frombuffer(blob, dtype="<f8").reshape(-1, 3)
                if len(coords) != len(names) or len(radii) != len(names):
                    raise ValueError("Compact vdM atom dictionary and coordinate lengths differ")
                yield path, ({"position": pos, "to": aa}, names, coords, radii)
        else:
            for path, pos, aa in self.db.execute(f"SELECT path,pos,aa FROM {source}"):
                if (pos, aa) in self.weighted.identity_counts:
                    yield path, self.weighted.materialize(path)

    def allows(self, path):
        return path in self._allowed

    def values(self, pos, aa, rng):
        """Use eligible tier sizes so filtered-out paths never force a draw."""
        if (pos, aa) not in self.identity_counts:
            return
        yield from self.weighted.values(pos, aa, rng, view=self)

    def materialize(self, path, *, resolve_pl_source=False):
        if not self.allows(path):
            raise KeyError(f"Placement is not eligible for this request: {path}")
        return self.weighted.materialize(path, resolve_pl_source=resolve_pl_source)

    def resolve_pl_provenance(self, path):
        if not self.allows(path):
            raise KeyError(f"Placement is not eligible for this request: {path}")
        return self.weighted.resolve_pl_provenance(path)

    def space_size(self, cap):
        """Count remaining sequence assignments, not compatible proposals."""
        counts = [1] + [0] * cap
        for aas in self.identities.values():
            for n in range(cap, 0, -1):
                counts[n] += counts[n - 1] * len(aas)
        return sum(counts[1:])

    def close(self):
        self.weighted.close()

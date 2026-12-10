"""Deduplicated natural-source evidence, separate from proposal quality.

An observation is keyed by (library, observation_id), independently of its
descriptor/symmetry hits. A PDB structure is a source, not an independent
evolutionary sample. Independent support is reported only when the caller
supplies a complete, externally established source-to-cluster mapping.

Rows require position, aa, library, observation_id and source_id. ``stratum``
identifies the chemical-group/backbone conditioning used for comparison.
These utilities do not change the sampler's uniform compact-bank prior.
"""
from __future__ import annotations

from collections import defaultdict
import json
import math


def _key(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def summarize_support(rows, *, independent_clusters=None, row_unit="descriptor_hit"):
    """Summarize hits, observations, structures and optional independent support.

``independent_clusters`` maps explicit source IDs to caller-validated
homology/redundancy cluster IDs. Unknown sources keep independent support
unmeasured; treating each unknown source as its own cluster is not supported.
"""
    if row_unit not in {"descriptor_hit", "placement_source_alias"}:
        raise ValueError("Specify descriptor hits or placement/source aliases as the input unit")
    groups = {}
    observation_sources = {}
    for row in rows:
        position, aa = row["position"], row["aa"]
        if type(position) is not int or position < 0 or not isinstance(aa, str) or not aa:
            raise ValueError("Support rows need a nonnegative position and amino-acid identity")
        stratum = row.get("stratum", "unspecified")
        key = (position, _key(stratum), aa)
        for field in ("library", "observation_id"):
            value = row[field]
            if value is None or isinstance(value, bool) or value == "" or value == [] or value == {} or value == ():
                raise ValueError(f"Support rows require a known, nonempty {field}")
        observation = (_key(row["library"]), _key(row["observation_id"]))
        source = row.get("source_id")
        if source is not None and (not isinstance(source, str) or not source):
            raise ValueError("source_id must be a nonempty string or None")
        identity = (source, aa)
        if observation in observation_sources and observation_sources[observation] != identity:
            raise ValueError("One library observation has conflicting source or amino-acid identities")
        observation_sources[observation] = identity
        if key not in groups:
            groups[key] = dict(position=position, aa=aa, stratum=stratum,
                               input_rows=0, observations=set(), sources=set(), missing=set())
        group = groups[key]
        group["input_rows"] += 1
        group["observations"].add(observation)
        if source is None:
            group["missing"].add(observation)
        else:
            group["sources"].add(source)
    result = []
    for key in sorted(groups):
        group = groups[key]
        observations, sources = group.pop("observations"), group.pop("sources")
        missing = group.pop("missing")
        known = (set() if independent_clusters is None else
                 {s for s in sources if s in independent_clusters and independent_clusters[s] is not None})
        complete = not missing and known == sources and independent_clusters is not None
        clusters = {_key(independent_clusters[s]) for s in known} if independent_clusters is not None else set()
        result.append(dict(**group, input_row_unit=row_unit,
                           descriptor_hits=group["input_rows"] if row_unit == "descriptor_hit" else None,
                           observation_frequency=len(observations),
                           structure_support=len(sources), missing_source_observations=len(missing),
                           independent_source_support=len(clusters) if complete else None,
                           clustered_sources=len(known),
                           unclustered_sources=len(sources - known),
                           source_ids=sorted(sources)))
    return result


def sequence_sampling_weights(summary, *, mode="uniform", pseudocount=0.0):
    """Return experimental weights separately for each position and stratum.

``structure_support`` uses one occurrence per source structure and AA;
``independent_support`` uses validated source clusters. Each resulting weight
is (support + pseudocount) / sum(support + pseudocount). These are empirical
support shares, not binding probabilities or free energies. ``uniform`` is the
existing compact-bank baseline. No weights cross chemical/backbone strata.
"""
    if mode not in {"uniform", "structure_support", "independent_support"}:
        raise ValueError("Unknown source-support weighting mode")
    if not math.isfinite(pseudocount) or pseudocount < 0:
        raise ValueError("pseudocount must be finite and nonnegative")
    groups = defaultdict(dict)
    strata = {}
    for row in summary:
        key = (row["position"], _key(row["stratum"]))
        if row["aa"] in groups[key]:
            raise ValueError("Duplicate position, stratum and amino-acid support row")
        strata[key] = row["stratum"]
        if mode == "uniform":
            mass = 1.0
        else:
            field = "structure_support" if mode == "structure_support" else "independent_source_support"
            value = row[field]
            if value is None:
                raise ValueError("Independent source support is unmeasured for this candidate")
            if mode == "structure_support" and row["missing_source_observations"]:
                raise ValueError("Structure-support weights require complete source identities")
            if not math.isfinite(value) or value < 0:
                raise ValueError("Support must be finite and nonnegative")
            mass = value + pseudocount
        groups[key][row["aa"]] = mass
    result = []
    for key in sorted(groups):
        masses = groups[key]
        total = math.fsum(masses.values())
        if total <= 0:
            raise ValueError("No observed support; choose an explicit prior instead")
        result.append(dict(position=key[0], stratum=strata[key], mode=mode,
                           pseudocount=pseudocount if mode != "uniform" else 0.0,
                           weights={aa: mass / total for aa, mass in sorted(masses.items())}))
    return result


def geometric_enrichment(cluster_counts):
    """COMBS-style ln(cluster size / mean nonempty cluster size), within one stratum.

The caller supplies the original, comparably sampled cluster inventory. Counts
from a target-specific geometry query are not the required background.
"""
    if not cluster_counts or any(type(n) is not int or n <= 0 for n in cluster_counts.values()):
        raise ValueError("Enrichment requires positive integer counts for all observed clusters")
    mean = math.fsum(cluster_counts.values()) / len(cluster_counts)
    return {key: math.log(count / mean) for key, count in cluster_counts.items()}

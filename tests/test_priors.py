import math

import pytest

from vdm_design.priors import geometric_enrichment, sequence_sampling_weights, summarize_support


def observation(aa, identity, source, position=4, stratum="amide:helix"):
    return dict(aa=aa, observation_id=identity, source_id=source, position=position,
                library="native-v1", stratum=stratum)


def test_symmetry_and_repeat_structures_do_not_inflate_support():
    # Ten symmetry hits from one observation, and another residue in that PDB,
    # must not outvote two different source structures solely by multiplicity.
    rows = [observation("N", "one", "1abc")] * 10
    rows += [observation("N", "two", "1abc"), observation("Q", "three", "2abc"),
             observation("Q", "four", "3abc")]
    summary = summarize_support(rows)
    n, q = summary
    assert (n["descriptor_hits"], n["observation_frequency"], n["structure_support"]) == (11, 2, 1)
    assert q["structure_support"] == 2
    assert n["independent_source_support"] is None
    assert sequence_sampling_weights(summary)[0]["weights"] == {"N": .5, "Q": .5}
    assert sequence_sampling_weights(summary, mode="structure_support")[0]["weights"] == {"N": 1 / 3, "Q": 2 / 3}


def test_homology_clusters_require_complete_mapping():
    rows = [observation("N", 1, "1abc"), observation("N", 2, "2abc")]
    complete = summarize_support(rows, independent_clusters={"1abc": "family1", "2abc": "family1"})
    assert complete[0]["independent_source_support"] == 1
    incomplete = summarize_support(rows, independent_clusters={"1abc": "family1"})
    assert incomplete[0]["independent_source_support"] is None
    assert incomplete[0]["unclustered_sources"] == 1
    with pytest.raises(ValueError, match="unmeasured"):
        sequence_sampling_weights(incomplete, mode="independent_support")


def test_missing_source_is_not_an_independent_sample():
    summary = summarize_support([observation("N", 1, None)], independent_clusters={})
    assert summary[0]["missing_source_observations"] == 1
    assert summary[0]["independent_source_support"] is None
    with pytest.raises(ValueError, match="complete source"):
        sequence_sampling_weights(summary, mode="structure_support")


def test_strata_and_positions_have_separate_denominators():
    summary = summarize_support([observation("N", 1, "1abc"),
                                 observation("Q", 2, "2abc", stratum="amide:sheet"),
                                 observation("Y", 3, "3abc", position=5)])
    weights = sequence_sampling_weights(summary, mode="structure_support")
    assert len(weights) == 3
    assert all(sum(row["weights"].values()) == 1 for row in weights)


def test_observation_cannot_claim_conflicting_sources():
    with pytest.raises(ValueError, match="conflicting"):
        summarize_support([observation("N", 1, "1abc"), observation("N", 1, "2abc")])


def test_observation_has_one_amino_acid_but_can_match_many_positions():
    with pytest.raises(ValueError, match="conflicting"):
        summarize_support([observation("N", 1, "1abc"), observation("Q", 1, "1abc")])
    assert len(summarize_support([observation("N", 1, "1abc"),
                                 observation("N", 1, "1abc", position=5)])) == 2


@pytest.mark.parametrize("missing", [None, "", [], {}])
def test_missing_observation_ids_cannot_be_counted(missing):
    with pytest.raises(ValueError, match="nonempty"):
        summarize_support([observation("N", missing, "1abc")])


def test_enrichment_uses_explicit_cluster_inventory():
    enrichment = geometric_enrichment({"common": 30, "rare": 10})
    assert enrichment == {"common": math.log(1.5), "rare": math.log(.5)}
    assert geometric_enrichment({"a": 7, "b": 7}) == {"a": 0, "b": 0}
    with pytest.raises(ValueError):
        geometric_enrichment({"unobserved": 0})

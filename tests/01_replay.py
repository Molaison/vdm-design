"""Replay a recorded task-260 parent schedule through the installed public API."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys
from time import perf_counter

from vdm_design import DesignEngine, DesignRequest


def placement(row, telemetry):
    # Work directories are unique. The fragment identifies the actual bank row.
    fields = dict(row)
    fields['placement_path'] = fields['placement_path'].split('#', 1)[1]
    fields.pop('designer_log', None)
    fields['source_provenance'] = {k: v for k, v in fields['source_provenance'].items() if k != 'bank'}
    if 'query_groups_sha' in fields.get('provenance', {}):
        # Bound groups embed the per-run path of the covalent connection receipt.
        goals = json.loads(Path(telemetry['goal_context']['path']).read_text())
        groups_ref = goals['ligand_query_groups']
        provenance = fields['provenance'].copy()
        assert provenance.pop('query_groups_sha') == groups_ref['sha256']
        chemistry = json.loads(Path(groups_ref['path']).read_text())
        if bound := chemistry.get('bound_connection'):
            ref = bound['connection_reference'].copy()
            bound['connection_reference'] = {**ref, 'path': json.loads(Path(ref['path']).read_text())}
        fields['provenance'] = {**provenance, 'query_groups': chemistry}
    return fields


def compare(result, reference):
    expected = reference['telemetry']
    assert result['status'] == 'proposed' and result['sequence'] == reference['sequence']
    actual = [placement(p, result['evidence']) for p in result['edits']]
    wanted = [placement(p, expected) for p in expected['placements']]
    if actual != wanted:
        raise AssertionError(json.dumps({'step': reference['step'], 'actual': actual, 'expected': wanted}))
    for key in ('step', 'geometry', 'requested_edit_count', 'repair_witness', 'goal_traversal', 'goal_expansions',
                'displaced_old_sidechain_contacts', 'prior_edit_count'):
        assert result['evidence'][key] == expected[key], key
    assert Path(result['preview']).read_bytes() == Path(expected['preview_path']).read_bytes(), 'full-complex preview'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('job', type=Path, help='Installation and request for the first parent')
    parser.add_argument('trajectory', type=Path, help='Frozen workload.json and records.jsonl directory')
    parser.add_argument('--cli-result', type=Path, help='Compare a previously generated first proposal')
    args = parser.parse_args()
    job = json.loads(args.job.read_text())
    workload = json.loads((args.trajectory / 'workload.json').read_text())
    records = [json.loads(line) for line in (args.trajectory / 'records.jsonl').read_text().splitlines()]
    parents = {p['id']: p['path'] for p in workload['parents']}
    assert workload['schedule'] == [r['parent'] for r in records]
    if 'seeds' in workload:
        assert workload['seeds'] == [r['seed'] for r in records]
    if args.cli_result:
        compare(json.loads(args.cli_result.read_text()), records[0])
    with DesignEngine.open(**job['installation']) as engine:
        for row in records:
            request = DesignRequest(**{**job['request'], 'structure': parents[row['parent']],
                                    'parent_id': row['parent'], 'mutable_sites': row['eligible_positions'],
                                    'step': row['step'], 'seed': row['seed'], 'edit_budget': workload['budget']})
            start = perf_counter()
            proposal = engine.propose(request)
            seconds = perf_counter() - start
            compare(asdict(proposal), row)
            assert not any(k.partition('.')[0] == 'astrolabe' for k in sys.modules)
            print(json.dumps(dict(step=proposal.evidence['step'], parent=row['parent'], seed=request.seed,
                                  edits=len(proposal.edits), geometry=proposal.evidence['geometry'],
                                  seconds=seconds, preview=proposal.preview)), flush=True)


if __name__ == '__main__':
    main()

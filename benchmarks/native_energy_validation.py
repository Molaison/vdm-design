"""Reassess archived intermediate candidates with the installed native policy.

Run inside the Astrolabe native runtime. This does not generate candidates and
does not reinterpret intermediate HB/BUN acceptance as final acceptance.
"""
from __future__ import annotations

import argparse
import copy
import gzip
import json
from pathlib import Path
import time
import traceback

from vdm_design.interaction_contract import AA3, ENERGY_POLICY_SHA256, assess
from vdm_design.native_worker import NativeObserver, canonical


def states_for(requirements):
    states = {f"{row['chain']}:{row['position']}": AA3[row['aa']]
              for row in requirements['edited_residues']}
    states.update({f"{row['chain']}:{row['position']}": row['residue_type']
                   for row in requirements['required_states']})
    return states


def without_times(observation):
    value = copy.deepcopy(observation)
    value.pop('audit_seconds', None)
    value['hydrogen_optimization'].pop('seconds', None)
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    observer = NativeObserver(args.output / 'worker')
    config = json.loads((args.archive / 'config/gpcr101-observer.json').read_text())['config']
    old = next(json.loads(line) for line in (args.archive / 'native-gpcr101-v1/records.jsonl').read_text().splitlines()
               if json.loads(line).get('status') == 'accepted')
    cli = json.loads((args.archive / 'native-astrolabe-gpcr-v3/proposal-evidence.json').read_text())
    cli_config = json.loads((args.archive / 'native-astrolabe-gpcr-v3/raw/repeat_001/vdm_ligand/VDMLigand/native-validation/native-config.json').read_text())
    cases = [
        ('N284K', old['preview'], old['request']['structure'], old['evidence']['interaction_validation']['requirements']),
        ('D273N', cli['preview_path'], cli['source_structure'], cli['interaction_validation']['requirements']),
        ('N284K-repeat', old['preview'], old['request']['structure'], old['evidence']['interaction_validation']['requirements']),
    ]
    started = time.perf_counter()
    summary = {'scope': 'final native energy reassessment of intermediate HB/BUN candidates',
               'energy_policy_sha256': ENERGY_POLICY_SHA256, 'cases': []}
    first = None
    for name, preview, parent, old_requirements in cases:
        request = {'request_id': name, 'preview': preview, 'parent': parent,
                   'required_states': states_for(old_requirements), 'config': cli_config if name == 'D273N' else config}
        case_started = time.perf_counter()
        try:
            result = observer.handle(request, {})
            requirements = copy.deepcopy(old_requirements)
            requirements['energy_policy_sha256'] = ENERGY_POLICY_SHA256
            assessment = assess(requirements, result['observation'], result['parent_observation'])
            result['reassessed_requirements'] = requirements
            result['assessment'] = assessment
            with gzip.open(args.output / (name + '.json.gz'), 'wt') as stream:
                stream.write(canonical(result) + '\n')
            energy = result['observation']['energy_pairs']
            before = result['parent_observation']['energy_pairs']
            row = {'name': name, 'status': 'ok', 'accepted': assessment['accepted'],
                   'reason': assessment['reason'], 'failures': assessment.get('failures'),
                   'native_pair_energy': assessment.get('native_pair_energy'),
                   'native_pair_energy_error': assessment.get('native_pair_energy_error'),
                   'hbonds_verified': len(assessment['verified_edges']),
                   'hbonds_declared': len(requirements['claims']),
                   'graph_edges': len(energy['pairs']), 'parent_graph_edges': len(before['pairs']),
                   'partition': energy['sidechain_partition_validation'],
                   'parent_partition': before['sidechain_partition_validation'],
                   'native_identity_sha256': result['observation']['native_identity_sha256'],
                   'protocol_sha256': result['observation']['protocol_sha256'],
                   'heavy_atoms_unchanged': result['observation']['heavy_atoms_unchanged'],
                   'hydrogen_optimization_performed': result['observation']['hydrogen_optimization']['performed'],
                   'parent_cache_hit': result['receipt'].get('parent_cache_hit'),
                   'seconds': time.perf_counter() - case_started}
            if name == 'N284K':
                first = without_times(result['observation'])
            if name == 'N284K-repeat':
                row['A_B_A_identical_observation_except_timing'] = first == without_times(result['observation'])
            summary['cases'].append(row)
        except Exception as error:
            traceback.print_exc()
            summary['cases'].append({'name': name, 'status': 'error', 'error': str(error),
                                     'seconds': time.perf_counter() - case_started})
        (args.output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
        print(json.dumps(summary['cases'][-1]), flush=True)
    # The qualified covalent parent tests loading and CountPair; it is not a
    # selected candidate and has no candidate-acceptance claim.
    request = json.loads((args.archive / 'native-zbv-parent-v1/request.json').read_text())
    request['request_id'] = 'qualified-ZBV-parent'
    request['required_states'] = {'A:13': 'CYS:SidechainConjugation', 'B:1': 'ZBV'}
    try:
        case_started = time.perf_counter()
        result = observer.handle(request, {})
        with gzip.open(args.output / 'qualified-ZBV-parent.json.gz', 'wt') as stream:
            stream.write(canonical(result) + '\n')
        energy = result['observation']['energy_pairs']
        pairs = [row for row in energy['pairs']
                 if {tuple(row[key].values()) for key in ('residue_a', 'residue_b')} == {('A', 13), ('B', 1)}]
        row = {'name': 'qualified-ZBV-parent', 'status': 'ok',
               'scope': 'qualified covalent loading and native Etable CountPair partition only',
               'graph_edges': len(energy['pairs']), 'covalent_pair': pairs,
               'partition': energy['sidechain_partition_validation'],
               'heavy_atoms_unchanged': result['observation']['heavy_atoms_unchanged'],
               'seconds': time.perf_counter() - case_started}
    except Exception as error:
        traceback.print_exc()
        row = {'name': 'qualified-ZBV-parent', 'status': 'error', 'error': str(error)}
    summary['cases'].append(row)
    summary['wall_seconds'] = time.perf_counter() - started
    (args.output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(row), flush=True)


if __name__ == '__main__':
    main()

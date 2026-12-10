"""Independent selected-native receipt/oracle review; no science module imports."""
import argparse
import gzip
import hashlib
import io
import json
import math
import re
from collections import Counter
from pathlib import Path

import numpy as np
from Bio.PDB import MMCIFParser, is_aa


def run(evidence, sources, calibration):
    calibration_bytes = calibration.read_bytes()
    d = json.loads(calibration_bytes)
    selection_path = evidence / 'library/selected-full1-chemistry.json'
    selection_bytes = selection_path.read_bytes()
    selection = json.loads(selection_bytes)
    annotations = [(p, a) for p in selection['proposals'] for a in p['annotations']]
    assert len(annotations) == len(d['rows']) == 25
    loaded = {}

    def load(path):
        if str(path) not in loaded:
            raw = path.read_bytes()
            txt = gzip.decompress(raw).decode() if str(path).endswith('.gz') else raw.decode()
            loaded[str(path)] = MMCIFParser(QUIET=True, auth_chains=False, auth_residues=True).get_structure(str(path), io.StringIO(txt))
        return loaded[str(path)]

    def dihedral(atoms):
        p = [a.coord.astype(float) for a in atoms]
        b0, b1, b2 = p[0]-p[1], p[2]-p[1], p[3]-p[2]
        b1 /= np.linalg.norm(b1)
        v, w = b0-np.dot(b0, b1)*b1, b2-np.dot(b2, b1)*b1
        return math.degrees(math.atan2(float(np.dot(np.cross(b1, v), w)), float(np.dot(v, w))))

    def measure_phi_psi(res):
        aa = [r for r in res.parent if is_aa(r, standard=True)]
        i = aa.index(res)
        out = {}
        for ang, prev, next_ in [('phi', i-1, i), ('psi', i, i+1)]:
            if prev < 0 or next_ >= len(aa):
                out[ang] = None
                continue
            p, n = aa[prev], aa[next_]
            if 'C' not in p or 'N' not in n or np.linalg.norm(p['C'].coord-n['N'].coord) > 2:
                out[ang] = None
                continue
            atoms = [p['C'], n['N'], n['CA'], n['C']] if ang == 'phi' else [p['N'], p['CA'], p['C'], n['N']]
            out[ang] = dihedral(atoms)
        return out

    def local_frame(res, ligand, names):
        ca = res['CA'].coord.astype(float)
        x = res['C'].coord.astype(float)-ca
        x /= np.linalg.norm(x)
        y = res['N'].coord.astype(float)-ca
        y -= float(np.dot(x, y))*x
        y /= np.linalg.norm(y)
        rotation = np.asarray([x, y, np.cross(x, y)])
        center = ligand[names[0]].coord.astype(float)
        points = [center]
        if len(names) > 1:
            ax = ligand[names[1]].coord.astype(float)-center
            ax /= np.linalg.norm(ax)
            points.append(center+ax)
        if len(names) > 2:
            v = ligand[names[2]].coord.astype(float)-center
            v -= float(np.dot(ax, v))*ax
            v /= np.linalg.norm(v)
            points.append(center+v)
        return np.asarray([rotation@(point-ca) for point in points])

    def angle(u, v, unsigned=False):
        den = float(np.linalg.norm(u)*np.linalg.norm(v))
        cos = float(np.dot(u, v))/den
        if unsigned:
            cos = abs(cos)
        return math.degrees(math.acos(max(-1., min(1., cos))))

    phi_max = geometry_max = 0.
    phi_count = 0
    independent_metrics = {}
    for i, row in enumerate(d['rows']):
        proposal, ann = annotations[i]
        assert (row['case'], row['proposal'], row['edit'], row['observation_id']) == (proposal['case'], proposal['ordinal'], ann['edit'], ann['oid'])
        src = ann['source']
        path = sources / Path(src['path']).name
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        assert row['source_sha256'] == digest
        assert row['expected_source_sha256'] == src['sha256']
        if digest != src['sha256']:
            assert row['status'] == 'source_snapshot_mismatch'
            continue
        assert row['status'] == 'measured'
        model, = [m for m in load(path) if str(m.serial_num or m.id+1) == src['protein'].get('model', '1')]

        def find(identity):
            found = [r for r in model[identity['label_asym_id']] if r.id[1] == identity['auth_seq_id'] and r.id[2].strip() == identity.get('insertion_code', '') and r.resname == identity['component']]
            assert len(found) == 1
            return found[0]

        protein, ligand = find(src['protein']), find(src['ligand'])
        parent = load(evidence / row['case'] / 'parent.cif')[0]
        target = parent['A'][int(re.fullmatch(r'[A-Z](\d+)[A-Z]', row['edit']).group(1))]
        for label, res in [('source', protein), ('target', target)]:
            computed = measure_phi_psi(res)
            for key, value in computed.items():
                original = row['backbone'][label].get(key)
                if value is None:
                    assert original is None
                else:
                    err = abs((value-original+180) % 360-180)
                    phi_max = max(phi_max, err)
                    phi_count += 1
                    assert err < 1e-8, (i, label, key, value, original)
        for mode in ('phi_psi', 'phi_psi_ss'):
            reject = unknown = False
            native, target_bb = row['backbone']['source'], row['backbone']['target']
            for angle_name in ('phi', 'psi'):
                x, y = native.get(angle_name), target_bb.get(angle_name)
                if x is None or y is None:
                    unknown = True
                elif min(abs(x-y), 360-abs(x-y)) > 35:
                    reject = True
            if mode == 'phi_psi_ss':
                x, y = native.get('sse'), target_bb.get('sse')
                if x is None or y is None:
                    unknown = True
                elif x != y:
                    reject = True
            assert row[mode] == ('reject' if reject else 'retain_unknown' if unknown else 'retain')
        if row['match_type'] != 'typed_frame':
            continue
        target_ligand, = list(parent['B'])
        a, b = local_frame(protein, ligand, ann['source_atoms']), local_frame(target, target_ligand, ann['query_atoms'])
        computed = {'position_A': float(np.linalg.norm(a[0]-b[0])), 'axis_deg': None, 'plane_deg': None}
        if len(a) > 1:
            computed['axis_deg'] = angle(a[1]-a[0], b[1]-b[0])
        if len(a) > 2:
            computed['plane_deg'] = angle(np.cross(a[1]-a[0], a[2]-a[0]), np.cross(b[1]-b[0], b[2]-b[0]), True)
        for key, value in computed.items():
            original = row['geometry'][key]
            if value is None:
                assert original is None
            else:
                err = abs(value-original)
                geometry_max = max(geometry_max, err)
                assert err < 1e-7, (i, key, value, original)
        independent_metrics[i] = computed
    for config in d['typed_sensitivity']:
        policy = config['tolerances']
        keep = []
        for i, values in independent_metrics.items():
            if values['position_A'] > policy['position_A']:
                continue
            if any(values[k] is not None and policy[k] is not None and values[k] > policy[k] for k in ('axis_deg', 'plane_deg')):
                continue
            keep.append(i)
        assert keep == config['retained_row_indices']
        assert len(keep) == config['retained_typed_aliases']
        assert len({(d['rows'][i]['case'], d['rows'][i]['proposal'], d['rows'][i]['edit']) for i in keep}) == config['selected_edit_instances_with_retained_PL_alias']
    measured = [r for r in d['rows'] if r['status'] == 'measured']
    summary = d['summary']
    assert summary['aliases'] == len(d['rows'])
    assert summary['measured'] == len(measured)
    assert summary['typed_measured'] == len(independent_metrics)
    assert summary['native_files_sha_verified'] == len({r['source_sha256'] for r in measured})
    for mode in ('phi_psi', 'phi_psi_ss'):
        assert summary[mode] == dict(Counter(r[mode] for r in measured))
    for label in ('source', 'target'):
        if label + '_ss_unknown_aliases' in summary:
            assert summary[label + '_ss_unknown_aliases'] == sum(r['backbone'][label].get('sse') is None for r in measured)
    return {'calibration_sha256': hashlib.sha256(calibration_bytes).hexdigest(),
        'selection_sha256': hashlib.sha256(selection_bytes).hexdigest(),
        'source_file_count': len(loaded)-2, 'measured_aliases': len(measured),
        'measured_observations': len({r['observation_id'] for r in measured}),
        'measured_pdb_ids': len({r['pdb_id'] for r in measured}),
        'selected_edit_instances': len({(r['case'], r['proposal'], r['edit']) for r in measured}),
        'typed_aliases_reconstructed': len(independent_metrics),
        'grid_memberships_verified': len(independent_metrics)*len(d['typed_sensitivity']),
        'native_dihedral_measurements_verified': phi_count,
        'max_phi_psi_error_deg': phi_max, 'max_geometry_error_A_or_deg': geometry_max,
        'summary_checked': summary,
        'note': 'Independent NumPy dihedral and local-frame reconstruction and scalar acos geometry; no science module imports. Selected finite angle errors are away from zero. DSSP values themselves require independent runtime output.'}


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--evidence', type=Path, required=True)
    parser.add_argument('--sources', type=Path, required=True)
    parser.add_argument('--calibration', type=Path, required=True)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    report = run(args.evidence, args.sources, args.calibration)
    serialized = json.dumps(report, indent=2, allow_nan=False) + '\n'
    if args.output:
        args.output.write_text(serialized)
    print(serialized)

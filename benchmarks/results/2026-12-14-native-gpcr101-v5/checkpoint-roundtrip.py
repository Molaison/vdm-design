import json,time,hashlib
from pathlib import Path
from vdm_design import DesignEngine
from vdm_design.interaction_contract import ENERGY_POLICY_SHA256
owned=Path('/xcf26/zpzeng/gitrepo/vdm-design/.local/candidate-repair-20261214')
run=owned/'native-gpcr101-v5'
out=owned/'checkpoint-roundtrip-v5'
out.mkdir(exist_ok=False)
snapshot_path=run/'snapshot-progress.json'
original=snapshot_path.read_bytes()
snapshot=json.loads(original)
manifest=json.loads((run/'manifest.json').read_text())
accepted=next(json.loads(line) for line in (run/'records.jsonl').read_text().splitlines() if json.loads(line)['status']=='accepted')
settings=dict(manifest['installation']);settings['output_dir']=str(out/'core')
started=time.perf_counter()
with DesignEngine.open(**settings) as engine:
 engine.restore_state(snapshot,binding=manifest['run_id'])
 restored=engine.snapshot_state(binding=manifest['run_id']).to_dict()
 assert restored==snapshot
 assert accepted['sequence'] in restored['payload']['pool']['seen']
 assert restored['identity']['interaction_energy_policy_sha256']==ENERGY_POLICY_SHA256
 engine.record_dispatched_combination(accepted['sequence'])
 replayed=engine.snapshot_state(binding=manifest['run_id']).to_dict()
 assert replayed==snapshot
 stats=dict(engine.validation_stats)
 assert stats.get('native_observations',0)==0
assert snapshot_path.read_bytes()==original
receipt={'status':'passed','scope':'public API state/seen/native protocol roundtrip only; no new candidate sampled','calls':['DesignEngine.open','restore_state','snapshot_state','record_dispatched_combination(existing sequence)','snapshot_state','shutdown'],'binding':manifest['run_id'],'snapshot_sha256':hashlib.sha256(original).hexdigest(),'complete_state_equal':True,'existing_delivered_sequence_retained':True,'duplicate_dispatch_replay_idempotent':True,'seen_sequence_count':len(restored['payload']['pool']['seen']),'native_validation_identity':restored['payload']['native_validation_identity'],'native_validation_protocol':restored['payload']['native_validation_protocol'],'energy_policy_sha256':ENERGY_POLICY_SHA256,'native_observer_counts':stats,'seconds':time.perf_counter()-started}
(out/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
print(json.dumps(receipt),flush=True)

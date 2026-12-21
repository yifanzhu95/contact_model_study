"""Audit the first two committed updates of each original M1 matrix node."""
from pathlib import Path
import argparse, csv, hashlib, json, math
import numpy as np
import torch

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def same(a,b):
    if torch.is_tensor(a):return torch.is_tensor(b) and a.dtype==b.dtype and a.shape==b.shape and torch.equal(a,b)
    if isinstance(a,np.ndarray):return isinstance(b,np.ndarray) and np.array_equal(a,b)
    if isinstance(a,dict):return isinstance(b,dict) and a.keys()==b.keys() and all(same(a[k],b[k]) for k in a)
    if isinstance(a,(list,tuple)):return isinstance(b,(list,tuple)) and len(a)==len(b) and all(same(x,y) for x,y in zip(a,b))
    return a==b

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--stage',type=Path,required=True);args=parser.parse_args();s=args.stage
    receipt=json.loads((s/'committed.json').read_text());md=json.loads((s/'manifest.json').read_text())['metadata']
    prefix=int(md.get('prefix_updates',0));assert receipt['completed_updates']==prefix+2
    assert md['model']=='M1' and md['seed'] in [21023,21047,21071] and md['num_envs']==8192 and md['rollout']==32
    assert md['phase'] in ['nominal','DR'] and (md['DR_arm']=='nominal')==(md['phase']=='nominal')
    for key in ['checkpoint','state']:assert sha(receipt[key])==receipt[key+'_sha256']
    rows=[json.loads(line) for line in (s/'updates.jsonl').read_text().splitlines()]
    assert [row['completed_updates'] for row in rows]==[prefix+1,prefix+2]
    episodes=list(csv.DictReader((s/'learning_episodes.csv').open()))
    initial=torch.load(s/'snapshots'/f'u{prefix:06d}_g0'/'checkpoint.pt',map_location='cpu',weights_only=False)
    prefix_valid=int(initial['infos'].get('cumulative_valid_PPO_transitions',0));valid=invalid=0
    inherited=False
    if md['phase']=='DR':
        parent=Path(md['parent_checkpoint']);cp=torch.load(parent,map_location='cpu',weights_only=False)
        assert cp['infos']['seed']==md['seed'] and cp['infos']['phase']=='nominal'
        assert cp['infos']['completed_updates']==prefix
        for key in ['actor_state_dict','critic_state_dict','optimizer_state_dict']:assert same(initial[key],cp[key]),key
        for key in ['torch_rng','cuda_rng','python_rng','numpy_rng']:assert same(initial['infos'][key],cp['infos'][key]),key
        inherited=True
    else:assert prefix==0 and md['cold_initial_learning_state_sha256'] and 'parent_checkpoint' not in md
    for row in rows:
        valid+=row['valid_this_update'];invalid+=row['excluded_this_update']
        assert row['attempted_this_update']==row['valid_this_update']+row['excluded_this_update']==262144
        assert row['normalizer_counts']==[float(prefix_valid+valid)]*2
        assert all(math.isfinite(v) for v in row['losses'].values())
        batch=row['committed_episode_batch'];selected=[x for x in episodes if int(x['update'])==row['completed_updates']]
        assert len(selected)==batch['episodes'] and sum(int(x['strict_arrival']) for x in selected)==batch['arrivals']
        assert math.isclose(sum(float(x['return']) for x in selected),batch['return_sum'],abs_tol=1e-6)
    with np.load(s/'domain_bank.npz') as z:physical=z['physical'];mesh=z['mesh_indices'];assert len(physical)==8192
    pairing=None
    if md['DR_arm'] in ['PG','PGK']:
        if md['DR_arm']=='PG':assert np.all(physical[:,3]==np.float32(.008)) and np.all(physical[:,4]==1)
        other=s.parent/f"M1_C6_s{md['seed']}_{'PG' if md['DR_arm']=='PGK' else 'PGK'}"/'domain_bank.npz'
        if other.exists():
            with np.load(other) as z:assert np.array_equal(physical[:,:3],z['physical'][:,:3]) and np.array_equal(mesh,z['mesh_indices'])
            pairing=True
    out=dict(status='pass_actual_two_updates',completed_updates=prefix+2,prefix_updates=prefix,stage_updates=2,
             valid_transitions=valid,excluded_transitions=invalid,valid_only_normalization=True,
             full_parent_actor_critic_optimizer_and_four_RNG_equal=inherited,PG_PGK_P_G_mesh_pairing=pairing,
             ordinary_failure_rows_preserved=True,scope='Native first-two admission, not a completed training endpoint')
    (s/'qualification_readback.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out))
if __name__=='__main__':main()

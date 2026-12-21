"""Independent CPU readback of the first two actual mixed-policy commits."""
import json,hashlib
from pathlib import Path
import torch
from mixed_metrics import MODELS

def verify(stage):
    stage=Path(stage);r=json.loads((stage/'committed.json').read_text());u=r['completed_updates'];assert u==2
    for key in ('checkpoint','state'):
        p=Path(r[key]);assert hashlib.sha256(p.read_bytes()).hexdigest()==r[key+'_sha256']
    cp=torch.load(r['checkpoint'],map_location='cpu',weights_only=False)
    state=torch.load(r['state'],map_location='cpu',weights_only=False)
    rows=[json.loads(s) for s in (stage/'updates.jsonl').read_text().splitlines()]
    models=[json.loads(s) for s in (stage/'model_updates.jsonl').read_text().splitlines()]
    assert [d['completed_updates'] for d in rows]==[1,2]
    assert [d['completed_updates'] for d in models]==[1,2]
    expected=sum(d['valid'] for r in models for d in r['by_model'].values())
    assert rows[-1]['normalizer_counts']==[expected,expected]
    assert set(d['model'] for d in state['by_pool'].values())==set(MODELS)
    for d in state['by_pool'].values():
        env=d['env']
        assert torch.isfinite(env['history']).all()
        for a in (d['qpos'],d['qvel'],d['activation'],d['control']):assert __import__('numpy').isfinite(a).all()
    for m in MODELS:
        ds=[d['env'] for d in state['by_pool'].values() if d['model']==m]
        assert sum(int(d['valid_controls_per_world'].sum()) for d in ds)==models[-1]['by_model'][m]['cumulative_valid']
        assert sum(int(d['invalid_controls_per_world'].sum()) for d in ds)==models[-1]['by_model'][m]['cumulative_excluded']
    info=cp['infos'];assert info['model']=='MODEL_DR' and info['prefix_updates']==0 and info['phase']=='DR'
    assert info['actor_observation_width']==159 and info['critic_observation_width']==77
    assert info['model_id_observation']==False
    assert all(all(__import__('math').isfinite(v) for v in r['losses'].values()) for r in rows)
    return dict(status='pass',valid_transitions=expected,updates=2,models=list(MODELS))

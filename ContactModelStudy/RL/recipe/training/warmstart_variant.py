"""Narrow, SHA-bound warmstart admission; unchanged recipes retain strict identity."""
import json,hashlib
from pathlib import Path

ADMISSIBLE={
    'C6U':{'recipe_id':['C6','C6U'],'reward.progress_clip_rad':[0.05,None]},
    'C6L':{'recipe_id':['C6','C6L'],'ppo.actor.distribution_cfg.std_range':[[0.05,1.0],[0.05,0.25]]},
}

def differences(a,b,prefix=''):
    if isinstance(a,dict) and isinstance(b,dict):
        result={}
        for key in sorted(set(a)|set(b)):
            path=f'{prefix}.{key}' if prefix else key
            if key not in a or key not in b:result[path]=[a.get(key),b.get(key)]
            else:result.update(differences(a[key],b[key],path))
        return result
    return {} if a==b else {prefix:[a,b]}

def admit(checkpoint,info,spec,proof_path):
    proof=json.loads(Path(proof_path).read_text())
    sha=hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest()
    assert proof['parent_checkpoint_sha256']==sha
    variant=spec['recipe_id']
    assert proof['parent_recipe']=='C6' and proof['variant_recipe']==variant and variant in ADMISSIBLE
    assert info['recipe_id']=='C6'
    assert info['model']=='M2' and info['seed']==proof['seed'] and info['completed_updates']==proof['prefix_units']
    diff=differences(info['spec'],spec)
    assert diff==ADMISSIBLE[variant],diff
    assert proof['allowed_spec_differences']==diff
    return dict(parent_checkpoint_sha256=sha,parent_recipe='C6',variant_recipe=variant,prefix_updates=info['completed_updates'],allowed_spec_differences=diff,proof_path=str(proof_path),optimizer_and_normalizer_retained=True,phase_unchanged=True)

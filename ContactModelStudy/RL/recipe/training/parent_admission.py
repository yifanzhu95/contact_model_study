"""Reject incompatible parent physics, initialization, and recipe semantics."""
from warmstart_variant import differences

from workspace import OUT,sha
SCENE_SHA=sha(OUT/'models/scene_rollout.xml')
# These historical scheduling descriptions are not read by run.py/Core/PPO.
# The actual phase dose is audited from atomic receipts and update logs.
ANNOTATION_ONLY={
    'dose.adaptive_stage_gate','dose.initial_DR_units',
    'dose.initial_nominal_units','dose.nominal_curve_check_spacing_units',
    'dose.ordinary_max_total_units','sampling.selection_status',
    'sampling_decision_applied',
    'physics.train_scene','initialization.train_bank','execution.namespace','preparation_namespace',
}


def admit(info,spec,metadata):
    assert info['scene_sha256']==metadata['scene_sha256']==SCENE_SHA,'Never warmstart a high/high trial from full geometry'
    assert info['scene_role']=='rollout' and info['cuda_graph'] is True
    assert info['initial']==metadata['initial']=='xy'
    assert info['bank_sha256']==metadata['bank_sha256'],'Initialization support changed on resume'
    assert info['control_dt']==metadata['control_dt']==.064
    assert info['episode_steps']==metadata['episode_steps']==500
    assert info['spec']['physics']['hand_acc']==info['spec']['physics']['obj_acc']=='high'
    assert not info['spec']['physics']['full_scene_for_training']
    for key in ['model','seed','num_envs','rollout']:assert info[key]==metadata[key]
    assert info['phase'] in ['nominal','DR']
    assert metadata['phase']=='DR' or info['phase']=='nominal','Do not import an old DR prefix into a nominal trial'
    assert info['physical_dr']==info['mesh_dr']==(info['phase']=='DR')
    raw=differences(info['spec'],spec)
    if info['recipe_id']==spec['recipe_id']:
        semantic={key:value for key,value in raw.items() if key not in ANNOTATION_ONLY}
        assert not semantic,('Unannounced same-name recipe change',semantic)
    return dict(status='pass',parent_geometry='high/high',scene_sha256=SCENE_SHA,bank_sha256=info['bank_sha256'],same_recipe=info['recipe_id']==spec['recipe_id'],annotation_only_differences={key:value for key,value in raw.items() if key in ANNOTATION_ONLY},variant_requires_separate_SHA_bound_admission=info['recipe_id']!=spec['recipe_id'])

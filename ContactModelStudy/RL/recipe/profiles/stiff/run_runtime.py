# Stop before importing Torch, Warp, or any simulator when preparation-only.
if __name__ == '__main__':
    import json as _gate_json
    import sys as _gate_sys
    from pathlib import Path as _GatePath
    _gate_file=_GatePath(__file__).resolve().parent.parent/'runtime_controls.json'
    if not _gate_json.loads(_gate_file.read_text()).get('execution_enabled',False):
        _gate_sys.exit('Preparation only: execution gate is disabled; no native imports or training started')

from workspace import *
import argparse,copy,random,time,traceback,socket
import numpy as np,torch,warp as wp
from runtime_unified_v2 import load_runtime
from recipe_env import Core
from runtime_env import RuntimeEnv as Env
from runtime_guard import RuntimeGuard as RecipeGuard
from train import previous
from runtime_runner import RuntimeRunner as Runner
from runtime_mask import RuntimeMask as LocalTransitionMask
from m2_interface import export_without_mode_change

def main():
    p=argparse.ArgumentParser();p.add_argument('--spec',type=Path,required=True);p.add_argument('--seed',type=int,required=True);p.add_argument('--phase',choices=['nominal','DR'],required=True);p.add_argument('--target-units',type=int,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--checkpoint',type=Path);p.add_argument('--envs',type=int);p.add_argument('--rollout',type=int);p.add_argument('--qualification',action='store_true');p.add_argument('--warmstart-variant-proof',type=Path);a=p.parse_args()
    out=a.output;out.mkdir(parents=True,exist_ok=False);start=time.monotonic();runner=env=core=None
    runtime_controls=json.loads((OUT.parent/'runtime_controls.json').read_text())
    assert runtime_controls['execution_enabled'], 'Preparation only: execution remains disabled'
    arm=os.environ.get('RL_DR_ARM','nominal')
    assert a.seed in runtime_controls['allowed_seeds'] and arm in ['nominal','PGK','PG','G']
    assert (a.phase=='nominal')==(arm=='nominal')
    assert bool(a.checkpoint)==(a.phase=='DR' or runtime_controls.get('same_phase',False)), 'Cold independent nominal roots; DR siblings use their own nominal parent'
    assert sha(a.spec)==runtime_controls['scientific_spec_sha256']
    import shutil
    snapshot=out/'source_snapshot';snapshot.mkdir()
    hashes={}
    for f in OUT.glob('*.py'):
        shutil.copy2(f,snapshot/f.name);hashes[f.name]=sha(f)
    write(out/'source_hashes.json',hashes)
    spec=json.loads(a.spec.read_text());n=a.envs or spec['sampling']['num_envs'];h=a.rollout or spec['sampling']['rollout'];batch=n*h;assert batch==262144 or (a.qualification and n==128),'Main8192x32 or optional4096x64 only'
    assert spec['physics']['hand_acc']==spec['physics']['obj_acc']=='high' and not spec['physics']['full_scene_for_training']
    force_recipe=any(spec['reward'].get(k,0) for k in ['torque_weight','cube_force_weight','self_force_weight'])
    if force_recipe and not a.qualification:
        force_proof=OUT/'qualification'/f"{spec['training_model']}_force_units.json"
        assert force_proof.exists() and json.loads(force_proof.read_text())['status']=='pass','Force14 requires native force/torque qualification; no silent omission'
    assert a.phase=='DR' or spec['DR']['schedule']=='staged'
    load_runtime(P/'runtime_lock_v1.json');torch.set_num_threads(4);wp.init();random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed)
    from calibrated_runtime import install
    install()
    try:
        core=Core(spec,a.phase,n,a.seed);env=Env(core,out)
        if spec['training_model']=='M1':
            from m1_minimal_recovery_v1 import install as install_minimal_recovery
            class RecoveryEvents:
                def append(self,record):
                    if record['cleared_nonfinite_force_entries']:
                        append(out/'minimal_recovery_events.jsonl',dict(UTC=utc(),**record))
            install_minimal_recovery(core.sim,RecoveryEvents(),verify=True)
        observed=env.get_observations()
        actor_width=observed['policy'].shape[-1]
        critic_width=observed['critic'].shape[-1] if core.reference else actor_width+(observed['domain'].shape[-1] if env.privileged_critic else 0)
        assert actor_width==spec['observation']['actor_input'] and critic_width==spec['observation']['critic_input'],(actor_width,critic_width,spec['observation'])
        cfg=copy.deepcopy(json.loads((P/'M2_authoritative_contract.json').read_text())['runner_config'])
        cfg['num_steps_per_env']=h;cfg['save_interval']=50;cfg['algorithm'].update(num_mini_batches=8)
        for key in ['gamma','lam','learning_rate','entropy_coef','num_learning_epochs','clip_param','value_loss_coef','use_clipped_value_loss','max_grad_norm','desired_kl','schedule']:
            if key in spec['ppo']['algorithm']:cfg['algorithm'][key]=spec['ppo']['algorithm'][key]
        cfg['actor']['distribution_cfg'].update(spec['ppo']['actor']['distribution_cfg'])
        cfg['obs_groups']={'actor':['policy'],'critic':['critic'] if core.reference else ['policy']+(['domain'] if env.privileged_critic else [])}
        md=dict(cohort=OUT.name,recipe_id=spec['recipe_id'],recipe=spec['reward'],model=spec['training_model'],seed=a.seed,num_envs=n,rollout=h,phase=a.phase,physical_dr=a.phase=='DR',mesh_dr=a.phase=='DR',initial='xy',scene_role='rollout',actual_scene=str(core.task.getModelPath()),scene_sha256=sha(core.task.getModelPath()),bank_sha256=core.bank_sha,control_dt=.064,episode_steps=500,success_terminal=spec['task']['success_terminal'],spec=spec,host=socket.gethostname(),cuda_graph=True,normalization_and_optimizer_preserved_on_stage_transition=True)
        md['DR_arm']=os.environ.get('RL_DR_ARM','nominal')
        md['M1_minimal_recovery_v1']=spec['training_model']=='M1'
        md['percentage_censor_stop_threshold']=None
        md.update(actor_observation_width=actor_width,critic_observation_width=critic_width,torch_version=torch.__version__,runtime_backend_config={k:v for k,v in vars(core.sim.config).items() if isinstance(v,(int,float,str,bool,type(None)))})
        from execution_identity import describe,learning_fingerprint
        md['execution_runtime']=describe()
        assert md['scene_sha256']==spec['physics']['train_scene_sha256']
        assert core.bank_sha==spec['initialization']['train_sha256']
        assert core.sim.mjm.na==16 and np.isfinite(core.sim.GetActivation()).all()
        previous.ENV_KEYS=list(dict.fromkeys(previous.ENV_KEYS+['history','valid_controls_per_world','invalid_controls_per_world','quality_totals']))
        previous.CORE_KEYS=list(dict.fromkeys(previous.CORE_KEYS+['goal_ids','previous_action']))
        runner=Runner(env,cfg,str(out/'logs'),'cuda:0',output=out,metadata=md)
        if not a.checkpoint:md['cold_initial_learning_state_sha256']=learning_fingerprint(runner)
        runner.local_numerical_mask=True;runner.readonly_metrics=False
        runner.runtime_controls=runtime_controls
        runner.mask_adapter=LocalTransitionMask(runner.alg,max_invalid_fraction=runtime_controls['max_excluded_fraction_per_update'])
        md['runtime_exclusion_rule']='engineering-envelope-v1; not an artifact verdict'
        md['percentage_censor_stop_threshold']=runtime_controls['max_excluded_fraction_per_update']
        from dataclasses import asdict
        from runtime_policy import Envelope
        md['runtime_envelope']=asdict(Envelope())
        md['runtime_controls_sha256']=sha(OUT.parent/'runtime_controls.json')
        md['local_development_run']=True
        offset=0
        if a.checkpoint:
            from release_inputs import resume_files
            state_path, committed_updates = resume_files(a.checkpoint, os.environ.get('RL_PARENT_RECEIPT_SHA256'))
            cp=torch.load(a.checkpoint,map_location='cpu',weights_only=False);info=cp['infos'];offset=int(info['completed_updates'])
            if offset != committed_updates:
                raise ValueError('Learner and committed update count differ.')
            if info['phase'] == 'DR' and info.get('DR_arm') not in (None, md['DR_arm']):
                raise ValueError('Mismatched DR arm on continuation.')
            assert info['phase']==(a.phase if runtime_controls.get('same_phase') else 'nominal') and info['seed']==a.seed
            expected=Path(runtime_controls['nominal_parent_checkpoints'][str(a.seed)])
            assert a.checkpoint.resolve()==expected.resolve(), 'PG and PGK must restore the same own-seed nominal checkpoint'
            from parent_admission import admit as admit_parent
            md['parent_admission']=admit_parent(info,spec,md)
            assert (info['model'],info['seed'],info['num_envs'],info['rollout'])==(md['model'],a.seed,n,h)
            if info['recipe_id']!=spec['recipe_id']:
                assert a.warmstart_variant_proof,'Recipe change requires explicit SHA-bound spec-diff proof'
                assert info['phase']==a.phase=='nominal','This qualified variant changes reward within nominal learning only'
                from warmstart_variant import admit
                md['warmstart_variant']=admit(a.checkpoint,info,spec,a.warmstart_variant_proof)
            else:assert info['recipe_id']==spec['recipe_id']
            runner.load(str(a.checkpoint),map_location='cuda:0');runner.completed_updates=offset;runner.current_learning_iteration=offset;previous.rng_set(previous.metadata_rng(info))
            prefix_invalid=int(info.get('cumulative_numerical_transition_exclusions',0))
            env.valid_controls_per_world.fill_(offset*h)
            # Preserve aggregate prefix accounting across deliberate stage-world reset.
            if prefix_invalid:
                whole,remainder=divmod(prefix_invalid,n)
                env.invalid_controls_per_world.fill_(whole);env.invalid_controls_per_world[:remainder]+=1
                env.valid_controls_per_world-=env.invalid_controls_per_world
            for name,module in [('actor',runner.alg.actor),('critic',runner.alg.critic)]:
                assert torch.isfinite(module.obs_normalizer.count)
            md.update(parent_checkpoint=str(a.checkpoint),prefix_updates=offset,stage_boundary_world_reset=True)
            state=torch.load(state_path,map_location='cpu',weights_only=False)
            if info.get('phase')==a.phase:
                previous.restore_visible(runner,state)
                md.update(stage_boundary_world_reset=False,same_phase_visible_state_restored=True,backend_hidden_warmstart_reinitialized=True)
            else:
                for key in ['valid_controls_per_world','invalid_controls_per_world']:
                    if key in state['env']:getattr(env,key).copy_(state['env'][key].to(env.device))
            if a.checkpoint and info.get('phase')==a.phase and not md.get('same_phase_visible_state_restored'):
                raise RuntimeError('Same-phase continuation requires paired committed visible state; no silent episode reset')
        runner.norm0=float(runner.alg.actor.obs_normalizer.count);runner.start_offset=offset
        guard=RecipeGuard(core,out);runner.guard=guard
        np.savez_compressed(out/'domain_bank.npz',physical=core.dr_bank,mesh_indices=getattr(core,'mesh_indices',np.full(n,4)))
        if spec['training_model'] in ['M3','M5']:
            np.savez_compressed(out/'native_domain_readback.npz',**getattr(core,'dr_readback',{}))
        write(out/'manifest.json',dict(UTC=utc(),metadata=md,runner_config=cfg,physical=core.dr_details,mesh=getattr(core,'mesh_details',None),graph_enabled=guard.graph is not None,argv=sys.argv))
        runner.persist(kind='initial_or_stage_resume');faults=runner.train_to(a.target_units)
        if force_recipe:
            from force_channels import qualify
            proof=qualify(core,out)
            if a.qualification:write(OUT/'qualification'/f"{spec['training_model']}_force_units.json",proof)
        export_without_mode_change(runner,out/'actor.pt',dict(md,completed_updates=runner.completed_updates,cumulative_transitions=runner.completed_updates*batch))
        runner.save(out/'checkpoint.pt')
        write(out/'result.json',dict(status='pass',UTC=utc(),completed_updates=runner.completed_updates,prefix_updates=offset,cumulative_controls=runner.completed_updates*batch,recoveries=faults,elapsed_seconds=time.monotonic()-start,episodes=env.diagnostics(),actor=str(out/'actor.pt'),checkpoint=str(out/'checkpoint.pt'),max_torch_reserved_bytes=torch.cuda.max_memory_reserved()))
    except BaseException:
        write(out/'failure.json',dict(UTC=utc(),traceback=traceback.format_exc(),last_committed=json.loads((out/'committed.json').read_text()) if (out/'committed.json').exists() else None,continue_other_jobs=True));raise
    finally:
        if runner:runner.logger.stop_logging_writer()
        if env:env.close()
        elif core:core.close()
if __name__=='__main__':main()

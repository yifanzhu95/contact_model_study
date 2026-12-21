"""Authorized cold full-model DR; one policy, one PPO batch, original task."""
from workspace import *
import argparse,copy,random,time,traceback,socket
import numpy as np,torch,warp as wp
from runtime_unified_v2 import load_runtime
from mixed_env import MixedEnv,MODELS,ARMS
from mixed_runner import MixedRunner,on_commit
from runtime_mask import RuntimeMask
from m2_interface import export_without_mode_change

def initialize(seed):
    load_runtime(P/'runtime_lock_v1.json');torch.set_num_threads(4);wp.init()
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    from calibrated_runtime import install
    install()

def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    spec=json.loads((OUT.parent/'full_model_spec.json').read_text())
    controls=json.loads((OUT.parent/'runtime_controls.json').read_text())
    assert controls['execution_enabled'] and spec['DR']['schedule']=='from_start'
    a.output.mkdir(parents=True,exist_ok=False);env=runner=None;start=time.monotonic()
    try:
        seed=controls['seed'];initialize(seed)
        env=MixedEnv(spec=spec,out=a.output,counts=spec['DR']['model_world_counts'],seed=seed)
        obs=env.get_observations();assert obs['policy'].shape==(8192,159) and obs['critic'].shape==(8192,77)
        cfg=copy.deepcopy(json.loads((P/'M2_authoritative_contract.json').read_text())['runner_config'])
        cfg['num_steps_per_env']=32;cfg['save_interval']=50;cfg['algorithm'].update(num_mini_batches=8)
        for k in ['gamma','lam','learning_rate','entropy_coef','num_learning_epochs','clip_param','value_loss_coef','use_clipped_value_loss','max_grad_norm','desired_kl','schedule']:
            if k in spec['ppo']['algorithm']:cfg['algorithm'][k]=spec['ppo']['algorithm'][k]
        cfg['actor']['distribution_cfg'].update(spec['ppo']['actor']['distribution_cfg'])
        cfg['obs_groups']={'actor':['policy'],'critic':['critic']}
        md=dict(model='MODEL_DR',training_models=ARMS,model_world_counts=spec['DR']['model_world_counts'],
            recipe_id=spec['recipe_id'],recipe=spec['reward'],spec=spec,seed=seed,num_envs=8192,rollout=32,
            phase='DR',physical_dr=True,mesh_dr=True,initial='xy',prefix_updates=0,scene_role='rollout',
            actor_observation_width=159,critic_observation_width=77,model_id_observation=False,
            single_shared_actor_critic_optimizer=True,control_dt=.064,episode_steps=500,
            host=socket.gethostname(),cuda_graph=True,independent_policy_pretraining=False,
            runtime_exclusion_rule='engineering-envelope-v1; not a simulator-artifact verdict',
            spec_sha256=sha(OUT.parent/'full_model_spec.json'),
            source_hashes={f.name:sha(f) for f in OUT.glob('*.py')})
        runner=MixedRunner(env,cfg,str(a.output/'logs'),'cuda:0',output=a.output,metadata=md)
        runner.local_numerical_mask=True;runner.readonly_metrics=False;runner.runtime_controls=controls
        runner.mask_adapter=RuntimeMask(runner.alg,max_invalid_fraction=controls['max_excluded_fraction_per_update'])
        runner.norm0=float(runner.alg.actor.obs_normalizer.count);runner.start_offset=0;runner.guard=env.guard
        from execution_identity import learning_fingerprint
        md['cold_initial_learning_state_sha256']=learning_fingerprint(runner)
        import adaptive_runtime_hook
        adaptive_runtime_hook.on_commit=on_commit
        write(a.output/'manifest.json',dict(UTC=utc(),metadata=md,runner_config=cfg,argv=sys.argv))
        snapshot=a.output/'source_snapshot';snapshot.mkdir()
        for f in OUT.glob('*.py'):__import__('shutil').copy2(f,snapshot/f.name)
        runner.persist(kind='cold_initial_DR')
        runner.train_to(controls['target_updates'])
        export_without_mode_change(runner,a.output/'actor.pt',dict(md,completed_updates=runner.completed_updates,
            cumulative_transitions=runner.completed_updates*262144))
        runner.save(a.output/'checkpoint.pt')
        review=json.loads((a.output/'adaptive_review.json').read_text()) if (a.output/'adaptive_review.json').exists() else None
        write(a.output/'result.json',dict(status='plateau' if review and review['plateau'] else 'stopped_at_boundary',
            UTC=utc(),completed_updates=runner.completed_updates,elapsed_seconds=time.monotonic()-start,
            adaptive_review=review,episode_statistics=env.diagnostics(),
            max_torch_reserved_bytes=torch.cuda.max_memory_reserved()))
    except BaseException:
        write(a.output/'failure.json',dict(UTC=utc(),traceback=traceback.format_exc(),
            last_committed=json.loads((a.output/'committed.json').read_text()) if (a.output/'committed.json').exists() else None))
        raise
    finally:
        if runner:runner.logger.stop_logging_writer()
        if env:env.close()

if __name__=='__main__':main()

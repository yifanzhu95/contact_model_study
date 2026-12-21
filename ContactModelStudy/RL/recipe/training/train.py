"""Official RSL PPO with bounded transactions and atomic restart bundles."""
from workspace import *
import argparse,copy,random,time,traceback
import numpy as np,torch,warp as wp
from goal_env import make_core,GoalEnv
from guard_v3 import Guard,LocalNumericalFault,CapacityFault
from learning_monitor import LearningRunner
from m2_interface import export_without_mode_change,live_training_state
from rsl_rl.runners.on_policy_runner import check_nan
import train_v3 as previous

previous.ENV_KEYS=list(dict.fromkeys(previous.ENV_KEYS+['history']))
previous.CORE_KEYS=list(dict.fromkeys(previous.CORE_KEYS+['goal_ids']))

RECIPES={
 'R0':dict(reward='R0',gamma=.99,init_std=.7,std_range=[.05,1.],lr=.001,entropy=.003,history=1,delta=.064),
 'R1':dict(reward='arrival',gamma=.99,init_std=.7,std_range=[.05,1.],lr=.001,entropy=.003,history=1,delta=.064),
 'R2':dict(reward='arrival',gamma=.997,init_std=.7,std_range=[.05,1.],lr=.001,entropy=.003,history=1,delta=.064),
 'R3':dict(reward='arrival_dense',gamma=.997,init_std=.7,std_range=[.05,1.],lr=.001,entropy=.003,history=1,delta=.064),
 'R4':dict(reward='arrival',gamma=.997,init_std=.25,std_range=[.03,.5],lr=.0003,entropy=.001,history=1,delta=.064),
 'R5':dict(reward='arrival',gamma=.997,init_std=.25,std_range=[.03,.5],lr=.0003,entropy=.001,history=3,delta=.064),
 'R6':dict(reward='arrival_unclipped',gamma=.997,init_std=.25,std_range=[.03,.5],lr=.0003,entropy=.001,history=1,delta=.064),
 'R7':dict(reward='arrival_unclipped',gamma=.997,init_std=.25,std_range=[.03,.5],lr=.0003,entropy=.001,history=1,delta=.064,success_terminal=True),
 'R8':dict(reward='arrival',gamma=.997,init_std=.25,std_range=[.03,.5],lr=.0003,entropy=.001,history=1,delta=.064,success_terminal=True),
}
# Preserve the low-exploration R4 factorial while permitting the same focused
# arrival-design comparison around the empirically stronger high-exploration
# R1 base. No existing recipe is redefined after seeing its outcomes.
RECIPES.update({
 'R9':dict(RECIPES['R1'],reward='arrival_unclipped'),
 'R10':dict(RECIPES['R1'],reward='arrival_unclipped',success_terminal=True),
 'R11':dict(RECIPES['R1'],success_terminal=True),
 'R20':dict(RECIPES['R1'],reward='potential_arrival',gamma=1.,success_terminal=True),
})
# A longer-horizon comparison must also be available for the useful high-noise
# terminal/unclipped bases. The low-noise R7/R8 bundle cannot isolate gamma.
GAMMA_VARIANTS={'R0':'R0_G997','R1':'R2','R9':'R9_G997','R10':'R10_G997','R11':'R11_G997'}
for original,alias in GAMMA_VARIANTS.items():
    if alias not in RECIPES:RECIPES[alias]=dict(RECIPES[original],gamma=.997)
# A history comparison must use the empirically useful reward/exploration base;
# R5 alone only measures history under the weak lower-exploration R4 package.
# Only the selected best current base is trained with its matching alias.
HISTORY_VARIANTS={'R0':'R0_H3','R1':'R12','R9':'R13','R10':'R14','R11':'R15','R20':'R16','R2':'R17','R3':'R18','R6':'R19','R7':'R21','R8':'R22','R4':'R5'}
HISTORY_VARIANTS.update({alias:alias+'_H3' for alias in GAMMA_VARIANTS.values() if alias!='R2'})
for original,alias in HISTORY_VARIANTS.items():
    if alias not in RECIPES:RECIPES[alias]=dict(RECIPES[original],history=3)
# One selected-base credit-assignment comparison, not an exhaustive sweep.
# Existing dictionaries remain unchanged for exact checkpoint compatibility.
GAE_VARIANTS={name:name+'_L99' for name in RECIPES}
for original,alias in GAE_VARIANTS.items():RECIPES[alias]=dict(RECIPES[original],gae_lambda=.99)

class Runner(LearningRunner):
    def record_update(self,**kw):
        end=int(kw['it'])+1;assert end==self.completed_updates+1
        expected=self.norm0+(end-self.start_offset)*self.env.num_envs*self.cfg['num_steps_per_env']
        assert [float(m.obs_normalizer.count) for m in (self.alg.actor,self.alg.critic)]==[expected]*2
        if not all(np.isfinite(float(v)) for v in kw['loss_dict'].values()):raise FloatingPointError('Nonfinite PPO loss')
        for m in (self.alg.actor,self.alg.critic):
            assert m.training and m.obs_normalizer.training
            if not all(torch.isfinite(t).all() for t in m.state_dict().values()):raise FloatingPointError('Nonfinite learning state')
        for s in self.alg.optimizer.state.values():
            if not all(not torch.is_tensor(v) or torch.isfinite(v).all() for v in s.values()):raise FloatingPointError('Nonfinite optimizer state')
        self.completed_updates=end;self.native_log(**kw)

    def persist(self,kind='learning_or_initial'):
        repair=getattr(self,'domain_repair',None)
        if getattr(self,'local_numerical_mask',False):
            self.metadata['cumulative_valid_PPO_transitions']=int(self.env.valid_controls_per_world.sum())
            self.metadata['cumulative_numerical_transition_exclusions']=int(self.env.invalid_controls_per_world.sum())
        if repair:
            self.commit_generation=getattr(self,'commit_generation',0)+1;slot=self.commit_generation%2;self.metadata['repair_commit_generation']=self.commit_generation
        else:slot=self.completed_updates%2
        folder=self.output/'commits';folder.mkdir(exist_ok=True)
        cp=folder/f'slot{slot}.pt';tmp=cp.with_suffix('.tmp.pt');self.save(tmp);tmp.replace(cp)
        c=self.env.env;q,v=c.sim.GetState()
        state=dict(qpos=q,qvel=v,activation=c.sim.GetActivation(),control=c.sim.GetControl(),env=previous.cpu(previous.take(self.env,previous.ENV_KEYS)),core=previous.cpu(previous.take(c,previous.CORE_KEYS)),events=previous.cpu(vars(c.events)),codec=previous.cpu(previous.take(c.codec,['calls','stats'])),logger=previous.cpu(previous.take(self.logger,previous.LOGGER_KEYS)),rng=previous.cpu(previous.rng_get()))
        if repair:state.update(domain_repair=repair.pack(),repair_commit_generation=self.commit_generation)
        p=folder/f'slot{slot}_state.pt';t=p.with_suffix('.tmp.pt');torch.save(state,t);t.replace(p)
        write(self.output/'committed.json',dict(UTC=utc(),completed_updates=self.completed_updates,checkpoint=str(cp),checkpoint_sha256=sha(cp),state=str(p),state_sha256=sha(p),backend_hidden_state_saved=False,visible_state_and_learning_atomic=True,commit_kind=kind,repair_commit_generation=getattr(self,'commit_generation',None)))

        if self.completed_updates%50==0 or self.completed_updates==self.start_offset:
            import shutil
            frozen=self.output/'snapshots'/f'u{self.completed_updates:06d}_g{getattr(self,"commit_generation",0)}'
            if not frozen.exists():
                frozen.mkdir(parents=True)
                for source,name in [(cp,'checkpoint.pt'),(p,'paired_state.pt')]:shutil.copy2(source,frozen/name)
                write(frozen/'manifest.json',dict(UTC=utc(),update=self.completed_updates,phase=self.metadata['phase'],
                    checkpoint_sha256=sha(frozen/'checkpoint.pt'),state_sha256=sha(frozen/'paired_state.pt'),
                    full_optimizer_normalization_and_four_RNG=True,activation_saved=True))

    def train_to(self,target,inject=False):
        e=self.env;c=e.env;H=self.cfg['num_steps_per_env'];self.alg.train_mode();self.logger.init_logging_writer();tx=previous.Transaction(self)
        start_it=self.completed_updates;faults=0;same_update_faults=0;no_progress_faults=0;injected=False;beg=time.monotonic()
        tail={k:[] for k in ['qpos','qvel','control','action','goal_id','clock','strict','technical','global_control']}
        trace_worlds=np.linspace(0,e.num_envs-1,min(8,e.num_envs),dtype=int)
        while self.completed_updates<target:
            campaign=__import__('json').loads((OUT/'campaign.json').read_text())
            freeze_text=campaign.get('freeze_UTC')
            freeze=__import__('datetime').datetime.fromisoformat(freeze_text) if freeze_text else None
            if Path(os.environ.get('RL_STOP_FILE',str(OUT/'STOP'))).exists() or (c.config.rollout_model=='M4' and (OUT/'M4_STOP.json').exists()) or campaign.get('training_abort_requested',False) or (freeze is not None and __import__('datetime').datetime.now(__import__('datetime').timezone.utc)>=freeze):
                # Exit at an atomic committed update, export the actual reached dose.
                break
            tx.capture();it=self.completed_updates;start=time.monotonic();synthetic_this_failure=False
            if getattr(self,'local_numerical_mask',False):
                e.current_update=it+1;e.current_rollout_attempt=f'{it+1}:{faults}:{time.time_ns()}';c.m4_update_pending=it+1
            measure=getattr(self,'readonly_metrics',False) and (it<3 or (it+1)%20==0);goal_samples=[];ppo_diagnostics=None
            trace_lengths={key:len(value) for key,value in tail.items()}
            try:
                obs=e.get_observations().to(self.device)
                with torch.inference_mode():
                    for step in range(H):
                        actions=self.alg.act(obs);obs,rewards,dones,extras=e.step(actions.to(e.device))
                        if it>=target-16 and step%3==0:
                            for key,value in [('qpos',e.boundary['qpos']),('qvel',e.boundary['qvel']),('control',e.boundary['control']),('action',actions),('goal_id',e.boundary['goal_ids']),('clock',e.boundary['clock']),('strict',e.boundary['strict']),('technical',e.boundary['technical'])]:tail[key].append(value[trace_worlds].detach().cpu().numpy().copy())
                            tail['global_control'].append(np.full(len(trace_worlds),it*H+step+1,dtype=np.int64))
                        if measure:goal_samples.append(e.boundary['goal_ids'])
                        if inject and not injected and step==4:injected=True;synthetic_this_failure=True;raise LocalNumericalFault([2])
                        check_nan(obs,rewards,dones);self.alg.process_env_step(obs,rewards,dones,extras)
                        if getattr(self,'local_numerical_mask',False):
                            technical=extras['technical_invalid'];logger_done=dones.clone();logger_done[technical]=0
                            self.logger.process_env_step(rewards,logger_done,extras,None);self.logger.cur_reward_sum[technical]=0;self.logger.cur_episode_length[technical]=0
                        else:self.logger.process_env_step(rewards,dones,extras,None)
                    stop=time.monotonic();collect=stop-start;start=stop;self.alg.compute_returns(obs)
                    if measure:ppo_diagnostics=self.metrics_module.storage_summary(self.alg,torch.stack(goal_samples),c.codec)
                if measure:
                    with self.metrics_module.UpdateMetrics(self.alg) as observer:losses=self.alg.update()
                    ppo_diagnostics.update(observer.summary())
                else:losses=self.alg.update()
                learn=time.monotonic()-start;self.current_learning_iteration=it
                self.record_update(it=it,start_it=start_it,total_it=target,collect_time=collect,learn_time=learn,loss_dict=losses,learning_rate=self.alg.learning_rate,action_std=self.alg.get_policy().output_std,rnd_weight=None)
            except (LocalNumericalFault,FloatingPointError,CapacityFault) as error:
                for key in tail:del tail[key][trace_lengths[key]:]
                faults+=1;same_update_faults+=1;no_progress_faults+=1
                bad=error.worlds if isinstance(error,LocalNumericalFault) else np.flatnonzero(self.guard.capfirst.numpy()>=0).tolist() if isinstance(error,CapacityFault) else []
                record=dict(UTC=utc(),update_not_committed=it+1,exception=str(error),fault_type=type(error).__name__,fault_index=faults,same_update_faults=same_update_faults,synthetic_fixture=synthetic_this_failure,attempted_control_steps=step+1,discarded_uncommitted_transitions=e.num_envs*(step+1),uncommitted_rollout_capacity=e.num_envs*H)
                record['fault_origin']=getattr(error,'origin','synthetic_fixture' if synthetic_this_failure else 'unspecified_nonphysics_learning_or_capacity_failure')
                record.update(tx.restore(bad))
                if len(bad):
                    with torch.inference_mode():
                        ids=torch.as_tensor(bad,device=e.device);e.history[ids]=c.observe()[ids,None,:].repeat(1,e.history_frames,1)
                repair=getattr(self,'domain_repair',None)
                if repair and isinstance(error,LocalNumericalFault) and record['fault_origin'] in ['substep_guard_nonfinite_physics','post_control_nonfinite_physics']:
                    changed=repair.on_fault(bad,tx,synthetic_this_failure)
                    if changed:
                        with torch.inference_mode():
                            ids=torch.as_tensor(changed['worlds'],device=e.device);e.history[ids]=c.observe()[ids,None,:].repeat(1,e.history_frames,1)
                        self.persist(kind='numerical_recovery_only_no_learning_update')
                        no_progress_faults=0
                        changed['repair_commit_generation']=self.commit_generation;record['domain_repair']=changed;append(self.output/'domain_repair_commits.jsonl',changed)
                if repair:record['faults_without_learning_or_domain_progress']=no_progress_faults
                append(self.output/'recoveries.jsonl',record)
                if c.config.rollout_model=='M4':
                    recent=[json.loads(x) for x in (self.output/'recoveries.jsonl').read_text().splitlines()]
                    frequent=sum(x['update_not_committed']>=max(1,it-49) for x in recent)>=3
                    if same_update_faults>=3 or frequent:
                        self.persist(kind='M4_numerical_stop')
                        write(OUT/'M4_STOP.json',dict(UTC=utc(),reason='frequent_numerical_faults',source=str(self.output),latest=record))
                        raise RuntimeError('M4_STOP: preserved learning/visible state after numerical fault threshold')
                if faults>(1024 if repair else 128) or (no_progress_faults if repair else same_update_faults)>16:raise RuntimeError('Bounded local recovery limit: no sustained progress in this attempt; supervisor resumes/defer this unit and continues other candidates') from error
                continue
            same_update_faults=0;no_progress_faults=0
            if getattr(self,'domain_repair',None):self.domain_repair.on_learning_commit()
            adaptive_return_sum=sum(r['return_'] for r in e.pending)
            episodes=e.commit_rows(self.completed_updates)
            episodes['return_sum']=adaptive_return_sum
            record=dict(UTC=utc(),completed_updates=self.completed_updates,cumulative_transitions=self.completed_updates*e.num_envs*H,losses={k:float(v) for k,v in losses.items()},learning_rate=float(self.alg.learning_rate),action_std=float(self.alg.get_policy().output_std.mean()),collect_seconds=collect,learn_seconds=learn,elapsed_train_seconds=time.monotonic()-beg,episode_statistics=e.diagnostics(),committed_episode_batch=episodes,recoveries=faults)
            record['action_diagnostics']=c.codec.diagnostics()
            if getattr(self,'local_numerical_mask',False):
                valid=int(e.valid_controls_per_world.sum());invalid=int(e.invalid_controls_per_world.sum());assert valid+invalid==self.completed_updates*e.num_envs*H
                record.update(cumulative_valid_PPO_transitions=valid,cumulative_numerical_transition_exclusions=invalid,rollout_attempt=e.current_rollout_attempt)
            if ppo_diagnostics:
                record['ppo_diagnostics']=ppo_diagnostics;append(self.output/'ppo_diagnostics.jsonl',dict(UTC=utc(),completed_updates=self.completed_updates,cumulative_transitions=self.completed_updates*e.num_envs*H,measurements=ppo_diagnostics))
            append(self.output/'updates.jsonl',record);write(self.output/'progress.json',record);self.persist()
            from adaptive_runtime_hook import on_commit
            if on_commit(self,record):break
            if c.config.rollout_model=='M4' and self.completed_updates-self.start_offset>=20 and (OUT/'cost_reference.json').exists():
                import statistics
                ref=json.loads((OUT/'cost_reference.json').read_text());rr=[json.loads(x) for x in (self.output/'updates.jsonl').read_text().splitlines()][-20:]
                seconds=statistics.median(x['collect_seconds']+x['learn_seconds'] for x in rr)
                usd_per_update=seconds*float(os.environ['RL_QUOTE_USD_H'])/3600
                if usd_per_update>3*ref['median_USD_per_update']:
                    write(OUT/'M4_STOP.json',dict(UTC=utc(),reason='unit_training_cost_above3x',source=str(self.output),median_seconds=seconds,USD_per_update=usd_per_update,reference=ref))
                    break
            if self.completed_updates%50==0:
                export_without_mode_change(self,self.output/f'actor_u{self.completed_updates:04d}.pt',dict(self.metadata,completed_updates=self.completed_updates,cumulative_transitions=self.completed_updates*e.num_envs*H));self.save(self.output/f'checkpoint_u{self.completed_updates:04d}.pt')
                import subprocess
                if getattr(self,'local_numerical_mask',False):
                    from local_mask_summary import summarize
                    summarize(e,self.completed_updates,H)
                if e.reward_kind=='potential_arrival':
                    subprocess.run([str(PYTHON),str(OUT/'audit_arrival_returns.py'),'--training-dir',str(self.output)],cwd=OUT,env=environment(),check=True)
                # Report generated by campaign controller, not inside the training update.
            if self.completed_updates%20==0:print(json.dumps({k:record[k] for k in ['UTC','completed_updates','cumulative_transitions','collect_seconds','learn_seconds','action_std','recoveries']}),flush=True)
        if tail['qpos']:
            np.savez_compressed(self.output/'training_tail_trace.npz',worlds=trace_worlds,mesh_indices=getattr(c,'mesh_indices',np.full(e.num_envs,4))[trace_worlds],physical_domains=c.dr_bank[trace_worlds],**{k:np.stack(v) for k,v in tail.items()})
        return faults

def main():
    p=argparse.ArgumentParser();p.add_argument('--model',default='M1',choices=['M1','M2','M6']);p.add_argument('--seed',type=int,default=9017);p.add_argument('--recipe',default='R0',choices=list(RECIPES));p.add_argument('--envs',type=int,default=4096);p.add_argument('--rollout',type=int,default=64);p.add_argument('--target',type=int,required=True);p.add_argument('--initial',default='xy',choices=['xy','xyz']);p.add_argument('--physics-dt',type=float,choices=[.001,.002,.004],default=.004);p.add_argument('--constraint-capacity',type=int,choices=[512]);p.add_argument('--command-lead',type=float,choices=[.15,.35]);p.add_argument('--actor-pose-only',action='store_true');p.add_argument('--mask-numerical-transitions',action='store_true');p.add_argument('--repair-numerical-domains',action='store_true');p.add_argument('--critic-phase',action='store_true');p.add_argument('--privileged-critic',action='store_true');p.add_argument('--scene-role',choices=['rollout','eval']);p.add_argument('--no-physical-dr',action='store_true');p.add_argument('--no-mesh',action='store_true');p.add_argument('--eager',action='store_true');p.add_argument('--inject',action='store_true');p.add_argument('--checkpoint',type=Path);p.add_argument('--resume-state',type=Path);p.add_argument('--output',required=True,type=Path);a=p.parse_args()
    assert not a.repair_numerical_domains or (a.model=='M1' and not a.no_physical_dr)
    assert not (a.repair_numerical_domains and a.mask_numerical_transitions)
    assert not a.mask_numerical_transitions or a.physics_dt==.004
    if a.mask_numerical_transitions:previous.ENV_KEYS=list(dict.fromkeys(previous.ENV_KEYS+['valid_controls_per_world','invalid_controls_per_world']))
    out=a.output;out.mkdir(parents=True,exist_ok=False);start=time.monotonic();cfg=json.loads((P/'M2_authoritative_contract.json').read_text())['runner_config'];recipe=copy.deepcopy(RECIPES[a.recipe])
    if a.actor_pose_only:
        assert recipe['history']==3 and not a.mask_numerical_transitions and not a.repair_numerical_domains
        fixture=OUT/'qualification/pose_actor_CPU.json';proof=json.loads(fixture.read_text());assert proof['status']=='pass' and proof['source_sha256']==sha(OUT/'pose_history_actor.py')
        cfg['actor']['class_name']='pose_history_actor:PoseHistoryActor'
    cfg['obs_groups']['critic']=['policy']+(['domain'] if a.privileged_critic else [])+(['phase'] if a.critic_phase else [])
    cfg['num_steps_per_env']=a.rollout;cfg['algorithm'].update(gamma=recipe['gamma'],learning_rate=recipe['lr'],entropy_coef=recipe['entropy']);cfg['actor']['distribution_cfg'].update(init_std=recipe['init_std'],std_range=recipe['std_range'])
    cfg['algorithm']['lam']=recipe.get('gae_lambda',cfg['algorithm']['lam'])
    random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed);core=env=runner=None
    try:
        core_factory,env_factory=make_core,GoalEnv
        if a.mask_numerical_transitions:
            from masked_goal_env import make_masked_core,MaskedGoalEnv
            core_factory,env_factory=make_masked_core,MaskedGoalEnv
        core=core_factory(a.model,a.envs,a.seed,initial=a.initial,physical_dr=not a.no_physical_dr,mesh_dr=not a.no_mesh,delta=recipe['delta'],success_terminal=recipe.get('success_terminal',False),scene_role=a.scene_role,physics_dt=a.physics_dt,command_lead=a.command_lead,constraint_capacity=a.constraint_capacity);env=env_factory(core,out,reward=recipe['reward'],history=recipe['history'],privileged_critic=a.privileged_critic,critic_phase=a.critic_phase)
        md=dict(constraint_capacity_request=a.constraint_capacity,constraint_capacity=int(core.sim.d.njmax),global_contact_capacity=int(core.sim.d.naconmax),command_lead=a.command_lead,command_lead_scope='control_boundary_only;native_ctrlrange_priority;not_substep_or_torque_cap' if a.command_lead is not None else None,numerical_domain_repair=a.repair_numerical_domains,domain_acceptance='conditional_on_numerical_validity_with_logged_actual_exposure' if a.repair_numerical_domains else 'original_static_domain_bank',critic_phase=a.critic_phase,physics_dt=a.physics_dt,physics_substeps_per_control=core.physics_substeps,privileged_critic=a.privileged_critic,critic_only_domain_columns=['mass_inertia_multiplier','friction_multiplier','box_scale','tau_s','damping_ratio','tip_scale'] if a.privileged_critic else [],scene_role=core.task_role,cohort=OUT.name,recipe_id=a.recipe,recipe=recipe,model=a.model,seed=a.seed,num_envs=a.envs,rollout=a.rollout,initial=a.initial,physical_dr=not a.no_physical_dr,mesh_dr=not a.no_mesh,goal_family='five other faces x four twists;20 fixed absolute endpoints',success='original strict arrival',training_success_terminal=recipe.get('success_terminal',False),evaluation_success_nonterminal=True,episode_steps=500,control_dt=.064,source_sha256=sha(__file__),bank_sha256=core.bank_sha,recovery_policy=dict(max_local_faults_per_attempt=128,max_retries_without_committed_update=16,repair_only_progress_counts_as_progress=a.repair_numerical_domains,changed_solver_or_learning_parameters=False))
        md['action_increment_convention']='.064*tanh beforeleadprojection; anti-windup pullbackmayexceedordinaryincrement; unchangednativecontrolrangepriority'
        md.update(actor_pose_only=a.actor_pose_only,actor_raw_features=73*recipe['history'],actor_effective_features=(51 if a.actor_pose_only else 73)*recipe['history'],history_span_seconds=(recipe['history']-1)*.064,actor_projection='Ignorehand/objectinstantvelocitybeforeactor_normalization;projectionembeddedinJIT;criticraw' if a.actor_pose_only else None)
        md['recovery_policy']['max_local_faults_per_attempt']=1024 if a.repair_numerical_domains else 128
        if a.repair_numerical_domains:md['recovery_policy'].update(max_distinct_world_fraction_repaired=.10,max_replacement_draws_fraction_of_worlds=.20,accepted_distribution_conditional=True)
        random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed)
        runner=Runner(env,cfg,str(out/'logs'),'cuda:0',output=out,metadata=md)
        runner.local_numerical_mask=a.mask_numerical_transitions
        md['local_numerical_mask']=a.mask_numerical_transitions
        if a.mask_numerical_transitions:
            from local_transition_mask import LocalTransitionMask
            runner.mask_adapter=LocalTransitionMask(runner.alg)
            md['numerical_censor_protocol']='local_transition_mask_v1; unchangedphysicalbank; pre-censorvaluebootstrap; invalidsamplesexcludedfromPPO'
        metrics_qualification=OUT/'qualification/ppo_readonly_metrics_CPU.json'
        runner.readonly_metrics=not a.mask_numerical_transitions and not a.actor_pose_only and metrics_qualification.exists() and json.loads(metrics_qualification.read_text()).get('status')=='pass' and json.loads(metrics_qualification.read_text()).get('source_sha256')==sha(OUT/'ppo_readonly_metrics.py')
        if runner.readonly_metrics:
            import ppo_readonly_metrics
            runner.metrics_module=ppo_readonly_metrics
        md['readonly_ppo_metrics']=runner.readonly_metrics;md['readonly_ppo_metrics_schedule']='first3andevery20committedupdates' if runner.readonly_metrics else None
        if a.mask_numerical_transitions:md['readonly_ppo_metrics_disabled_reason']='The observer has not been qualified for variable valid-sample minibatches; do not report all-slot summaries as valid-transition metrics.'
        if a.actor_pose_only:md['readonly_ppo_metrics_disabled_reason']='Optional readonly observer not qualified for custom projected actor; standard PPO losses/episodes remain logged.'
        offset=0
        if a.repair_numerical_domains:
            from domain_repair import DomainRepair
            runner.domain_repair=DomainRepair(runner);runner.commit_generation=0
        if a.checkpoint:
            x=torch.load(a.checkpoint,map_location='cpu',weights_only=False);offset=int(x['infos']['completed_updates']);assert x['infos']['recipe']==recipe and x['infos']['model']==a.model and x['infos']['seed']==a.seed
            assert x['infos'].get('constraint_capacity',300)==int(core.sim.d.njmax),'Allocationmigrationrequiresanexplicitseparatestage; never silentlyresumeunderdifferentshapes'
            assert x['infos'].get('command_lead')==a.command_lead
            assert x['infos'].get('actor_pose_only',False)==a.actor_pose_only,'Do not silently change actor input semantics on resume'
            assert x['infos'].get('numerical_domain_repair',False)==a.repair_numerical_domains
            assert x['infos'].get('local_numerical_mask',False)==a.mask_numerical_transitions
            if a.repair_numerical_domains:assert a.resume_state,'Repaired model domains require their paired visible/model state bundle'
            assert x['infos'].get('physics_dt',.004)==a.physics_dt and x['infos'].get('critic_phase',False)==a.critic_phase
            assert x['infos']['physical_dr']==(not a.no_physical_dr) and x['infos']['mesh_dr']==(not a.no_mesh), 'Domain/geometry stage transitions require explicit implementation; do not silently resume'
            assert x['infos'].get('scene_role','rollout')==core.task_role and x['infos'].get('privileged_critic',False)==a.privileged_critic
            assert x['infos']['num_envs']==a.envs and x['infos']['rollout']==a.rollout and x['infos']['initial']==a.initial
            runner.load(str(a.checkpoint),map_location='cuda:0');runner.completed_updates=offset;runner.current_learning_iteration=offset;previous.rng_set(previous.metadata_rng(x['infos']))
            md.update(parent_checkpoint=str(a.checkpoint),prefix_updates=offset)
            # Preserve immutable intermediate exports across process retries so
            # the queue can still evaluate the declared earlier checkpoints.
            import shutil
            source=a.checkpoint.parent.parent if a.checkpoint.parent.name=='commits' else a.checkpoint.parent
            for pattern in ['actor_u*.pt','checkpoint_u*.pt']:
                for prior in source.glob(pattern):
                    dose=int(prior.stem.rsplit('u',1)[1])
                    if dose<=offset:shutil.copy2(prior,out/prior.name)
        if a.resume_state:
            restored=torch.load(a.resume_state,map_location='cpu',weights_only=False)
            if a.repair_numerical_domains:
                runner.domain_repair.restore(restored['domain_repair']);runner.commit_generation=restored['repair_commit_generation']
            previous.restore_visible(runner,restored);env.outcomes.setdefault('success_terminations',0);md['hidden_backend_state_reinitialized']=True
        elif offset:
            md['episode_reset_on_stage_boundary']=True
        runner.norm0=float(runner.alg.actor.obs_normalizer.count);runner.start_offset=offset
        from control_guard import install_guard
        guard=install_guard(core,out,'eager' if a.eager else 'graph');runner.guard=guard
        import shutil
        snapshot=out/'source_snapshot';snapshot.mkdir()
        sources={}
        for source in OUT.glob('*.py'):
            shutil.copy2(source,snapshot/source.name);sources[str(source)]=sha(source)
        np.savez_compressed(out/'domain_bank.npz',physical=core.dr_bank,mesh_indices=getattr(core,'mesh_indices',np.full(a.envs,4)))
        write(out/'manifest.json',dict(UTC=utc(),metadata=md,runner_config=cfg,mesh=getattr(core,'mesh_details',None),physical=getattr(core,'dr_details',None),argv=sys.argv,protected=protected(),source_hashes=sources))
        runner.persist(kind='initial_or_resume');faults=runner.train_to(a.target,a.inject)
        export_without_mode_change(runner,out/'actor.pt',dict(md,completed_updates=runner.completed_updates,cumulative_transitions=runner.completed_updates*a.envs*a.rollout));runner.save(out/f'checkpoint_complete_{a.target}.pt')
        if a.repair_numerical_domains:runner.domain_repair.finalize()
        mask_summary=None
        if a.mask_numerical_transitions:
            from local_mask_summary import summarize
            mask_summary=summarize(env,runner.completed_updates,a.rollout)
        write(out/'result.json',dict(status='pass',UTC=utc(),local_mask_summary=mask_summary,main_selection_eligible=mask_summary['main_selection_eligible'] if mask_summary else True,completed_updates=runner.completed_updates,prefix_updates=offset,added_transitions=(runner.completed_updates-offset)*a.envs*a.rollout,cumulative_transitions=runner.completed_updates*a.envs*a.rollout,recoveries=faults,elapsed_seconds=time.monotonic()-start,episode_statistics=env.diagnostics(),max_torch_allocated_bytes=torch.cuda.max_memory_allocated(),max_torch_reserved_bytes=torch.cuda.max_memory_reserved(),checkpoint=str(out/f'checkpoint_complete_{a.target}.pt'),actor=str(out/'actor.pt')))
    except BaseException:
        write(out/'failure.json',dict(UTC=utc(),traceback=traceback.format_exc(),last_committed=json.loads((out/'committed.json').read_text()) if (out/'committed.json').exists() else None,continue_independent_campaign_units=True));raise
    finally:
        if runner:runner.logger.stop_logging_writer()
        if env:env.close()
        elif core:core.close()
if __name__=='__main__':main()

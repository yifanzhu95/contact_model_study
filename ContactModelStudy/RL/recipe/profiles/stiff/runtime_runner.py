"""Versioned runner glue. No retries, no domain removal, no changes to PPO objectives."""
from pathlib import Path
import copy
import json
import math
import os
import random
import time
import traceback
import numpy as np
import torch
from train import Runner as BaselineRunner, previous
from workspace import write, append, utc, sha
from runtime_policy import valid_torch


def rng_snapshot():
    return dict(torch=torch.get_rng_state().cpu().clone(),
                cuda=torch.cuda.get_rng_state().cpu().clone(),
                numpy=copy.deepcopy(np.random.get_state()), python=random.getstate())


def cpu_copy(x):
    if torch.is_tensor(x):
        return x.detach().cpu().clone()
    if isinstance(x, dict):
        return {k: cpu_copy(v) for k, v in x.items()}
    if isinstance(x, (tuple, list)):
        return type(x)(cpu_copy(v) for v in x)
    return copy.deepcopy(x)


class RuntimeRunner(BaselineRunner):
    def record_update(self, **kw):
        end=int(kw['it'])+1
        if end != self.completed_updates+1:
            raise ValueError('Nonsequential learning commit')
        valid=int(self.env.valid_controls_per_world.sum())
        expected=self.norm0+valid-self.valid_at_start
        counts=[float(m.obs_normalizer.count) for m in (self.alg.actor,self.alg.critic)]
        if counts != [float(expected)]*2:
            raise ValueError(f'Valid-only normalization accounting mismatch: {counts} != {expected}')
        if not all(math.isfinite(float(x)) for x in kw['loss_dict'].values()):
            raise FloatingPointError('Nonfinite PPO loss')
        for m in (self.alg.actor,self.alg.critic):
            if not m.training or not m.obs_normalizer.training:
                raise ValueError('Training/normalizer mode changed')
            if not all(torch.isfinite(x).all() for x in m.state_dict().values()):
                raise FloatingPointError('Nonfinite model or normalizer state')
        for state in self.alg.optimizer.state.values():
            if not all(not torch.is_tensor(x) or torch.isfinite(x).all() for x in state.values()):
                raise FloatingPointError('Nonfinite optimizer state')
        self.completed_updates=end
        self.native_log(**kw)

    def _seal_uncommitted(self, update, step, error):
        e=self.env
        payload=dict(update_pending=update, vector_controls_attempted=step+1,
                     pending_episode_rows=cpu_copy(e.pending),
                     completed_episode_CSV=str(self.output/'learning_episodes.csv'),
                     note_on_CSV='Rows beyond committed.json are retained attempt evidence, never accepted metrics.',
                     unfinished=dict(returns=cpu_copy(e.returns),length=cpu_copy(e.length),
                                     strict_ever=cpu_copy(e.strict_ever),
                                     bank_rows=e.env.bank_rows.copy()),
                     episode_statistics=cpu_copy(e.diagnostics()),
                     latest_runtime_event=self.guard.latest_event,
                     accepted_for_learning=False,
                     note='Attempt is preserved separately; last committed checkpoint remains authoritative.',
                     error=repr(error), physical_hidden_state_saved=False)
        folder=self.output/'uncommitted_attempts'
        folder.mkdir(exist_ok=True)
        path=folder/f'update{update:06d}_{time.time_ns()}.pt'
        with path.open('xb') as f:
            torch.save(payload,f)
        return dict(path=str(path),sha256=sha(path),pending_episodes=len(e.pending))

    def train_to(self, target, inject=False):
        if inject:
            raise ValueError('Synthetic fixtures must never enter this production path')
        e=self.env;c=e.env;h=self.cfg['num_steps_per_env'];self.alg.train_mode()
        self.logger.init_logging_writer()
        self.valid_at_start=int(e.valid_controls_per_world.sum())
        start_it=self.completed_updates;beg=time.monotonic()
        wall=float('inf') if self.runtime_controls['max_wall_seconds'] is None else float(self.runtime_controls['max_wall_seconds'])
        while self.completed_updates<target:
            if Path(os.environ.get('RL_STOP_FILE',str(self.output.parent/'STOP'))).exists() or time.monotonic()-beg>=wall:
                write(self.output/'stopped_at_boundary.json',dict(UTC=utc(),
                      completed_updates=self.completed_updates,reason='STOP_or_wall_limit',
                      no_uncommitted_update_started=True))
                break
            it=self.completed_updates;step=-1;gradient_norms=[]
            e.current_update=it+1;e.current_rollout_attempt=f'{it+1}:0:{time.time_ns()}'
            before_valid=int(e.valid_controls_per_world.sum())
            before_invalid=int(e.invalid_controls_per_world.sum())
            control_ledger=[]
            try:
                obs=e.get_observations().to(self.device);start=time.monotonic()
                with torch.inference_mode():
                    for step in range(h):
                        preq,prev=c._state()
                        prevalid=valid_torch(preq,prev,c._goals)
                        if not bool(prevalid.all()) or not all(torch.isfinite(x).all() for x in obs.values()):
                            raise FloatingPointError('Invalid pre-action state; no supported bootstrap boundary')
                        rng=rng_snapshot()
                        actions=self.alg.act(obs)
                        if not torch.isfinite(actions).all() or not torch.isfinite(self.alg.transition.values).all():
                            raise FloatingPointError('Nonfinite policy output/value; stop instead of deleting policy errors')
                        self.guard.set_context(update_pending=it+1,control_in_rollout=step+1,
                            observations_before=obs,action=actions,value_before=self.alg.transition.values,
                            qpos_before=preq.clone(),qvel_before=prev.clone(),
                            previous_control=c._target.clone(),
                            clock=c._steps.clone(),goal_ids=c.goal_ids.clone(),
                            goals=c._goals.clone(),bank_rows=c.bank_rows.copy(),
                            partial_return=e.returns.clone(),length=e.length.clone(),
                            known_prior_arrival=e.strict_ever.clone(),rng_before_action=rng)
                        obs,rewards,dones,extras=e.step(actions.to(e.device))
                        invalid=extras['technical_invalid']
                        extras['pre_boundary_valid']=prevalid
                        if not torch.isfinite(rewards).all() or not all(torch.isfinite(x).all() for x in obs.values()):
                            raise FloatingPointError('Nonfinite post-reset observation/reward')
                        self.alg.process_env_step(obs,rewards,dones,extras)
                        logger_done=dones.clone();logger_done[invalid]=0
                        self.logger.process_env_step(rewards,logger_done,extras,None)
                        self.logger.cur_reward_sum[invalid]=0;self.logger.cur_episode_length[invalid]=0
                        valid=~invalid;b=e.boundary
                        # For valid transitions the original reward is unchanged.
                        distance=(b['qpos'][:,16:19]-b['goals'][:,:3]).double().norm(dim=1)
                        speed=b['qvel'][:,16:19].double().norm(dim=1)
                        record=dict(update_pending=it+1,control_in_rollout=step+1,
                                    attempted=c.num_envs,valid=int(valid.sum()),invalid=int(invalid.sum()),
                                    finite_envelope_excluded=len(self.guard.latest_event['finite_envelope_worlds']) if self.guard.latest_event else 0,
                                    nonfinite_physics_excluded=len(self.guard.latest_event['nonfinite_physics_worlds']) if self.guard.latest_event else 0,
                                    ordinary_drops=int((b['drop']&valid).sum()),
                                    reward_min=float(rewards[valid].min()) if bool(valid.any()) else None,
                                    max_distance_m=float(distance[valid].max()) if bool(valid.any()) else None,
                                    max_speed_m_s=float(speed[valid].max()) if bool(valid.any()) else None)
                        control_ledger.append(record);append(self.output/'controls.jsonl',record)
                    self.alg.compute_returns(obs)
                collect=time.monotonic()-start;start=time.monotonic()
                original=torch.nn.utils.clip_grad_norm_

                def observe_norm(params,*args,**kwargs):
                    norm=original(params,*args,**kwargs);gradient_norms.append(float(norm));return norm

                torch.nn.utils.clip_grad_norm_=observe_norm
                try:
                    losses=self.alg.update()
                finally:
                    torch.nn.utils.clip_grad_norm_=original
                if not all(math.isfinite(x) for x in gradient_norms):
                    raise FloatingPointError('Nonfinite gradient norm')
                learn=time.monotonic()-start;self.current_learning_iteration=it
                self.record_update(it=it,start_it=start_it,total_it=target,collect_time=collect,
                    learn_time=learn,loss_dict=losses,learning_rate=self.alg.learning_rate,
                    action_std=self.alg.get_policy().output_std,rnd_weight=None)
                valid_delta=int(e.valid_controls_per_world.sum())-before_valid
                invalid_delta=int(e.invalid_controls_per_world.sum())-before_invalid
                if valid_delta+invalid_delta != c.num_envs*h:
                    raise ValueError('Attempted/valid/excluded sample counts do not balance')
                if valid_delta != self.mask_adapter.last_valid_count:
                    raise ValueError('Environment and PPO valid-mask counts disagree')
                pending=copy.deepcopy(e.pending)
                batch=dict(episodes=len(pending),arrivals=sum(r['strict_arrival'] for r in pending),
                           return_sum=sum(r['return_'] for r in pending))
                record=dict(UTC=utc(),completed_updates=self.completed_updates,
                    cumulative_transitions=self.completed_updates*c.num_envs*h,
                    cumulative_valid_PPO_transitions=int(e.valid_controls_per_world.sum()),
                    cumulative_numerical_transition_exclusions=int(e.invalid_controls_per_world.sum()),
                    attempted_this_update=c.num_envs*h,valid_this_update=valid_delta,
                    excluded_this_update=invalid_delta,committed_episode_batch=batch,
                    losses={k:float(v) for k,v in losses.items()},
                    normalizer_counts=[float(m.obs_normalizer.count) for m in (self.alg.actor,self.alg.critic)],
                    preclip_gradient_norms=gradient_norms,learning_rate=float(self.alg.learning_rate),
                    episode_statistics=e.diagnostics(),collect_seconds=collect,learn_seconds=learn,
                    min_valid_control_reward=min(r['reward_min'] for r in control_ledger if r['reward_min'] is not None),
                    max_valid_control_distance_m=max(r['max_distance_m'] for r in control_ledger if r['max_distance_m'] is not None),
                    max_valid_control_speed_m_s=max(r['max_speed_m_s'] for r in control_ledger if r['max_speed_m_s'] is not None),
                    ordinary_failure_rows_preserved=True,elapsed_train_seconds=time.monotonic()-beg)
                # CSV and update rows are attempt evidence until committed.json is published.
                actual=e.commit_rows(self.completed_updates)
                if actual['episodes'] != batch['episodes'] or actual['arrivals'] != batch['arrivals']:
                    raise ValueError('Completed-episode CSV summary mismatch')
                append(self.output/'updates.jsonl',record)
                self.persist()
                write(self.output/'progress.json',record)
                # Preserve the original convergence rule and periodic exports.
                if self.runtime_controls.get('validate_first_two') and self.completed_updates==self.start_offset+2:
                    import subprocess,sys
                    verifier=Path(__file__).resolve().parent.parent/'verify_qualification_CPU.py'
                    cpu_env=os.environ.copy();cpu_env['CUDA_VISIBLE_DEVICES']=''
                    subprocess.run([sys.executable,'-B',str(verifier),'--stage',str(self.output)],
                                   check=True,env=cpu_env)
                    write(self.output/'first_two_admission.json',dict(status='pass',
                          stage_updates=2,prefix_updates=self.start_offset,continued_in_same_process=True,no_world_or_optimizer_reset=True))
                if self.runtime_controls.get('preserve_original_stopping') and self.completed_updates%50==0:
                    from m2_interface import export_without_mode_change
                    export_without_mode_change(self,self.output/f'actor_u{self.completed_updates:04d}.pt',
                        dict(self.metadata,completed_updates=self.completed_updates,
                             cumulative_transitions=self.completed_updates*c.num_envs*h))
                    self.save(self.output/f'checkpoint_u{self.completed_updates:04d}.pt')
                if self.runtime_controls.get('preserve_original_stopping'):
                    from adaptive_runtime_hook import on_commit
                    if on_commit(self,record):
                        break
                print(json.dumps({k:record[k] for k in ['completed_updates','valid_this_update',
                      'excluded_this_update','losses','elapsed_train_seconds']}),flush=True)
            except BaseException as error:
                receipt=self.output/'committed.json'
                already_committed=(receipt.exists() and json.loads(receipt.read_text())['completed_updates']>=it+1)
                if already_committed:
                    write(self.output/'post_commit_failure.json',dict(UTC=utc(),
                          update_already_committed=it+1,traceback=traceback.format_exc(),
                          last_committed_receipt=str(receipt),no_automatic_retry=True))
                    raise
                sealed=self._seal_uncommitted(it+1,step,error)
                write(self.output/'uncommitted_failure.json',dict(UTC=utc(),update_not_committed=it+1,
                      traceback=traceback.format_exc(),sealed=sealed,no_automatic_retry=True))
                raise
        return 0


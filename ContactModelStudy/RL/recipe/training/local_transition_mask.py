"""Experimental censoring of only undefined physics transitions in RSL PPO.

All-finite execution delegates to official RSL calculations unchanged. With an
invalid transition, its loss is excluded and preceding valid data bootstrap at
the finite pre-censor value. This is not an unbiasedness claim for an undefined
physics continuation.
"""
import torch
from rsl_rl.storage import RolloutStorage


class MaskCoverageError(RuntimeError):pass


class LocalTransitionMask:
    def __init__(self,alg,max_invalid_fraction=None):
        assert not alg.actor.is_recurrent and not alg.critic.is_recurrent and alg.rnd is None and alg.symmetry is None and not alg.is_multi_gpu
        self.alg=alg;self.storage=alg.storage;self.max_invalid_fraction=max_invalid_fraction
        self.valid=torch.ones((self.storage.num_transitions_per_env,self.storage.num_envs),dtype=torch.bool,device=self.storage.device)
        self.storage.valid_transition_mask=self.valid
        self.original_process=alg.process_env_step;self.original_returns=alg.compute_returns;self.original_generator=self.storage.mini_batch_generator
        alg.process_env_step=self.process;alg.compute_returns=self.compute_returns;self.storage.mini_batch_generator=self.generator
        self.last_valid_count=0;self.last_invalid_count=0

    def process(self,obs,rewards,dones,extras):
        invalid=extras.get('technical_invalid')
        invalid=torch.zeros(self.storage.num_envs,dtype=torch.bool,device=self.storage.device) if invalid is None else invalid.to(device=self.storage.device,dtype=torch.bool).reshape(-1)
        assert invalid.shape==(self.storage.num_envs,)
        self.valid[self.storage.step].copy_(~invalid)
        if not bool(invalid.any()):return self.original_process(obs,rewards,dones,extras)
        assert 'time_outs' not in extras,'This prototype uses finite-horizon terminal boundaries, not timeout reward bootstrapping'
        pseudo=rewards.clone();pseudo.reshape(-1)[invalid]=self.alg.transition.values.detach().reshape(-1)[invalid]
        if not torch.isfinite(pseudo).all():raise FloatingPointError('Invalid pre-censor value; use whole-update rollback')
        cut=dones.clone();cut.reshape(-1)[invalid]=1
        return self.original_process(obs,pseudo,cut,extras)

    def compute_returns(self,obs):
        count=int(self.valid.sum());total=self.valid.numel();self.last_valid_count=count;self.last_invalid_count=total-count
        if count<2 or (self.max_invalid_fraction is not None and 1-count/total>self.max_invalid_fraction):
            raise MaskCoverageError(f'Numerical censoring exceeds qualified rollout limit: valid={count}/{total}; retain evidence and defer this unit')
        self.original_returns(obs)
        if count==total:return
        # Internal pseudo-reward makes invalid A_t exactly0; valid t-1 still
        # bootstraps at old V(s_t). Never normalize using invalid samples.
        raw=self.storage.returns-self.storage.values
        torch.testing.assert_close(raw[~self.valid],torch.zeros_like(raw[~self.valid]),rtol=0,atol=0)
        values=raw[self.valid]
        if not self.alg.normalize_advantage_per_mini_batch:values=(values-values.mean())/(values.std()+1e-8)
        self.storage.advantages=torch.zeros_like(raw);self.storage.advantages[self.valid]=values

    def generator(self,num_mini_batches,num_epochs=8):
        if bool(self.valid.all()):
            yield from self.original_generator(num_mini_batches,num_epochs);return
        st=self.storage;batch_size=st.num_envs*st.num_transitions_per_env
        assert batch_size%num_mini_batches==0,'Prototype requires the same divisible baseline batch layout'
        # Exactly one original-size permutation, as official RSL uses. Remove
        # only invalid indices, then retain every remaining sample each epoch.
        indices=torch.randperm(batch_size,requires_grad=False,device=st.device);indices=indices[self.valid.flatten()[indices]]
        assert len(indices)>=num_mini_batches
        batches=torch.tensor_split(indices,num_mini_batches)
        obs=st.observations.flatten(0,1);actions=st.actions.flatten(0,1);values=st.values.flatten(0,1);returns=st.returns.flatten(0,1);logp=st.actions_log_prob.flatten(0,1);advantages=st.advantages.flatten(0,1);params=tuple(p.flatten(0,1) for p in st.distribution_params)
        for epoch in range(num_epochs):
            for ids in batches:
                yield RolloutStorage.Batch(observations=obs[ids],actions=actions[ids],values=values[ids],returns=returns[ids],old_actions_log_prob=logp[ids],advantages=advantages[ids],old_distribution_params=tuple(p[ids] for p in params))

"""Task-adapted recipes. Frozen high geometry, canonical DR support, local masks."""
from workspace import *
import numpy as np,torch,warp as wp
from tensordict import TensorDict
from masked_goal_env import MaskedGoalCore,MaskedGoalEnv
from ContactModelStudy.RL.Encoding import quaternion_matrix,rotation6
from guard_v3 import Guard
from action_interface_v2 import _live

def reward_action_signal(actions,cfg):
    # Existing recipes retain their exact clipped-latent signal. New tanh
    # action regularization explicitly opts into the actually decoded signal.
    signal=cfg.get('action_rate_signal','clipped_latent')
    assert signal in ['clipped_latent','decoded_tanh']
    return actions.tanh() if signal=='decoded_tanh' else actions.clamp(-1,1)

class Core(MaskedGoalCore):
    def __init__(self,spec,phase,n,seed,split='train',bank=None,model=None):
        self.spec=spec;self.reference=spec['observation']['profile'].startswith('reference')
        self.substep_lead=spec['action']['substep_live_lead']
        model=model or spec['training_model'];self.dr_arm=os.environ.get('RL_DR_ARM','G' if phase=='DR' else 'nominal');self.evaluating=split!='train';physical=phase=='DR' and not self.evaluating
        bank=Path(bank) if bank else OUT/f'initialization_xy/{split}.npz'
        # M5 evaluation uses the same GoalCore but never a training mask assertion.
        if self.evaluating and model=='M5':
            from goal_env import GoalCore
            GoalCore.__init__(self,model,n,seed,bank,split,physical_dr=False,mesh_dr=False,success_terminal=False,scene_role='eval')
        else:
            super().__init__(model,n,seed,bank,split,physical_dr=physical,mesh_dr=physical,success_terminal=spec['task']['success_terminal'],scene_role='rollout',command_lead=spec['action']['lead_rad'])
        self.codec.delta=spec['action']['increment_rad']
        self.codec.spec=dict(self.codec.spec,delta=self.codec.delta,transform='hardclip' if spec['action']['transform'].startswith('hard_clip') else 'tanh',lead=spec['action']['lead_rad'])
        if spec['action'].get('clip_target_to_physical_joint_range'):
            self.codec.lower=torch.maximum(self.codec.lower,self.encoder.q_low)
            self.codec.upper=torch.minimum(self.codec.upper,self.encoder.q_high)
            assert torch.all(self.codec.lower<self.codec.upper)
        self.previous_action=torch.zeros((n,16),device=self.device)
        self.reward_action=self.previous_action.clone()
        self.joint_lower=self.encoder.q_low;self.joint_upper=self.encoder.q_high
        self.force_recipe=any(spec['reward'].get(k,0) for k in ['torque_weight','cube_force_weight','self_force_weight'])

    def _settle(self,q,v,u):
        if self.evaluating and self.config.rollout_model=='M5':
            self.dr_bank=np.tile(np.array([1,1,1,.02,1],np.float32),(self.num_envs,1));self.dr_details={'evaluation_fixed_world':True}
            return self.bank_q.copy(),self.bank_v.copy()
        from domain_v1 import bank_for
        import dr_adapter_v1
        n=self.num_envs;seed=self.assignment_seed
        canonical=bank_for(self.config.rollout_model,'C',4096,seed)
        if self.physical_dr:
            assert self.dr_arm=='G', 'This isolated execution is G-only'
            from g_only_bank_CPU import bank_for as g_bank_for
            canonical,_=g_bank_for(self.config.rollout_model,4096,seed)
        rows=np.arange(n)%4096
        if self.mesh_dr:
            import mesh_bank
            idx=np.random.default_rng(np.random.SeedSequence([20261121,seed,982])).integers(0,9,4096)[rows]
            self.mesh_details=mesh_bank.apply(self,idx)
        if self.config.rollout_model=='M5':
            from m5_domain import apply
            apply(self,canonical[rows],self.physical_dr)
        else:
            if self.config.rollout_model=='M3':
                from m3_adapter import apply
                apply(self,canonical[rows])
            else:dr_adapter_v1.apply(self,'ALL' if self.physical_dr else 'C',canonical[rows])
            self.dr_details.update(canonical_support=4096,support_index_rule='world%4096;8192duplicatescomplete4096support',friction_multiplier_range=[1,1],G_only=self.physical_dr,P_randomized=False,K_randomized=False)
        return self.bank_q.copy(),self.bank_v.copy()

    def step(self,actions):
        if not self.auto_reset:
            from goal_env import GoalCore
            return GoalCore.step(self,actions)
        return super().step(actions)

    def _observe(self):
        if not self.reference:return super()._observe()
        q,v=self._state();rc=quaternion_matrix(q[:,19:23]);rg=quaternion_matrix(self._goals[:,3:7])
        return torch.cat([q[:,self.encoder.q_ids],self._target,q[:,16:19]-self._goals[:,:3],rotation6(rc),rotation6(rg),rotation6(rg@rc.transpose(1,2))],dim=1).float()

    def critic_reference(self):
        q,v=self._state();rot=quaternion_matrix(q[:,19:23]);omega=(rot@v[:,19:22,None]).squeeze(-1)
        obj=self.sim.mjm.body('obj').id
        if hasattr(self,'dr_bank'):
            domains=torch.as_tensor(self.dr_bank[:,:2],device=self.device)
            pm=domains[:,0:1]*float(self.sim.mjm.body_mass[obj]);mu=domains[:,1:2]*float(self.sim.mjm.geom('obj').friction[0])
        else:pm=torch.full((self.num_envs,1),float(self.sim.mjm.body_mass[obj]),device=self.device);mu=torch.full_like(pm,float(self.sim.mjm.geom('obj').friction[0]))
        pieces=[self._observe(),v[:,:16],v[:,16:19],omega,pm,mu]
        if self.spec['observation'].get('critic_clock'):pieces.append((1-self._steps.float()/500)[:,None])
        return torch.cat(pieces,1).float()

class Env(MaskedGoalEnv):
    def __init__(self,core,output):
        s=core.spec
        super().__init__(core,output,reward='arrival' if s['recipe_id']=='C2' else 'R0',history=s['observation']['history_frames'],privileged_critic=s['observation']['critic_input']==225)
        self.quality_totals={k:0. for k in ['action_rate','joint_limit','spin','wall','torque','cube_force','self_force']}
        if core.reference:assert self.history.shape[-1]==53
    def get_observations(self):
        obs=super().get_observations()
        if self.env.reference:obs['critic']=self.env.critic_reference()
        return obs
    def step(self,actions):
        import masked_goal_env
        from hold_env import feedback as original
        core=self.env;cfg=core.spec['reward'];core.reward_action=reward_action_signal(actions,cfg)
        quality={}
        def feedback(before,after,velocity,goals,drop,strict):
            r=original(before,after,velocity,goals,drop,strict)
            reward=r['reward']*(cfg['global_scale']/.064)
            if cfg.get('progress_clip_rad') is None:
                qb=before[:,19:23].double();g=goals[:,3:7].double();theta_before=2*torch.acos(((qb*g).sum(1)/(qb.norm(dim=1)*g.norm(dim=1))).abs().clamp(0,1))
                progress=cfg['progress_weight']*(theta_before-r['angle']);reward+=cfg['global_scale']*(progress-r['parts']['progress']);r['parts']['progress']=progress
            if cfg['action_rate_weight']:
                quality['action_rate']=cfg['action_rate_weight']*(core.reward_action-core.previous_action).square().sum(1)
                joint=after[:,core.encoder.q_ids]
                quality['joint_limit']=cfg['joint_limit_weight']*((core.joint_lower-joint).relu()+(joint-core.joint_upper).relu()).sum(1)
                quality['spin']=cfg['spin_weight']*(velocity[:,19:22].norm(dim=1)-cfg['spin_free_rad_s']).relu().square()
                quality['wall']=cfg['wall_weight']*(r['position']-cfg['wall_margin_m']).relu().square()
                if core.force_recipe:
                    torque,force,self_force=core.force_channels.tensors()
                    quality['torque']=cfg['torque_weight']*torque.square().sum(1)
                    quality['cube_force']=cfg['cube_force_weight']*(force-cfg['cube_force_free_N']).relu().square()
                    quality['self_force']=cfg['self_force_weight']*(self_force-cfg['self_force_free_N']).relu().square()
                for key in list(quality):quality[key]*=cfg['global_scale']
                reward=reward+sum(quality.values())
            r['reward']=reward
            return r
        masked_goal_env.feedback=feedback
        try:obs,reward,done,extras=super().step(actions)
        finally:masked_goal_env.feedback=original
        for k,v in quality.items():self.quality_totals[k]+=float(v.masked_fill(extras['technical_invalid'],0).sum())
        core.previous_action.copy_(core.reward_action);core.previous_action[done.bool()]=0
        return obs,reward,done,extras
    def diagnostics(self):
        d=super().diagnostics();scale=self.env.spec['reward']['global_scale']
        d['reward_component_totals']={k:v*(scale/.064) if k!='recipe_delta' else v for k,v in d['reward_component_totals'].items()}
        return dict(d,quality_penalty_totals=self.quality_totals,reward_global_scale=scale)

@wp.kernel
def check_activation(act:wp.array2d(dtype=wp.float32),last:wp.array2d(dtype=wp.float32),first:wp.array(dtype=int),flags:wp.array(dtype=int),k:int):
    w=wp.tid()
    bad=False
    for j in range(16):
        if not wp.isfinite(act[w,j]):bad=True
    if bad:
        flags[w]=flags[w] | 16
        if first[w]<0:first[w]=k
    else:
        for j in range(16):last[w,j]=act[w,j]

class RecipeGuard(Guard):
    def __new__(cls,core,out):
        if core.config.rollout_model=='M5':
            from m5_domain import M5TrainingGuard
            return M5TrainingGuard(core,out)
        if core.config.rollout_model=='M3':
            from m3_adapter import M3Guard
            return M3Guard(core,out)
        return super().__new__(cls)
    def __init__(self,core,out):
        self.live=core.substep_lead
        self.forces=core.force_recipe
        if self.forces:
            from force_channels import Channels
            core.force_channels=Channels(core)
        if self.live:
            self.endpoint=wp.clone(core.sim.DeviceState().ctrl)
            self.lead_ids=wp.array(core.encoder.q_ids.cpu().numpy(),dtype=int,device=core.sim.config.device)
            self.lead_lower=wp.from_torch(core.codec.lower.contiguous());self.lead_upper=wp.from_torch(core.codec.upper.contiguous())
            self.lead_stats=wp.zeros(2,dtype=wp.int64,device=core.sim.config.device)
            original=core.sim.SetControl
            def set_control(u):
                original(u);wp.copy(self.endpoint,core.sim.DeviceState().ctrl)
            core.sim.SetControl=set_control
        super().__init__(core,out,'graph')
        assert self.graph is not None,'CUDA Graph required'
    def observe(self,k):
        super().observe(k)
        if 'activation' not in self.last:self.last['activation']=wp.empty_like(self.d.act)
        wp.launch(check_activation,dim=self.core.num_envs,inputs=[self.d.act,self.last['activation'],self.first,self.flags,k],device=self.sim.config.device)
    def body(self):
        if not self.live and not self.forces:return super().body()
        self.observed_bits.zero_();self.first_overflow_bits.zero_();self.first_contacts.fill_(-1);self.first_rows.fill_(-1);self.warning_first.fill_(-1);self.warning_bits.zero_()
        self.first.fill_(-1);self.flags.zero_();self.capfirst.fill_(-1);self.peaks.zero_();self.observe(0)
        if self.forces:self.core.force_channels.clear()
        for k in range(16):
            if self.live:wp.launch(_live,dim=self.endpoint.shape,inputs=[self.endpoint,self.d.qpos,self.lead_ids,self.lead_lower,self.lead_upper,self.core.spec['action']['lead_rad']],outputs=[self.d.ctrl,self.lead_stats],device=self.sim.config.device)
            self.native(1);self.observe(k+1)
            if self.forces:self.core.force_channels.sample()

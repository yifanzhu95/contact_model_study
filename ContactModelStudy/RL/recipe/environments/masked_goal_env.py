"""Versioned local numerical-censor training prototype; default GoalEnv unchanged."""
from workspace import *
from goal_env import GoalCore,GoalEnv,feedback,COMPONENTS
import numpy as np,torch,warp as wp

class MaskedGoalCore(GoalCore):
    def __init__(self,*args,**kwargs):
        model=args[0] if args else kwargs['model'];assert model in ['M1','M2','M3','M4','M5','M6']
        super().__init__(*args,**kwargs);assert self.physics_substeps==16 and self.config.physics_dt==.004
        self.isolate_training_numerics=True

    def step(self,actions):
        from guard_v3 import LocalNumericalFault
        bad=~torch.isfinite(actions).all(1)
        if bad.any():
            error=LocalNumericalFault(torch.nonzero(bad).flatten().cpu().tolist());error.origin='nonfinite_policy_action';raise error
        before=self._state()[0].clone();command=self.codec.decode(actions,self._target)
        self.sim.SetControl(wp.from_torch(command.contiguous()));guard_bad=[]
        try:self.sim.Step_GPU(self.physics_substeps);self.sim.CheckCapacity()
        except LocalNumericalFault as error:
            error.origin='substep_guard_nonfinite_physics'
            # Experimental training protocol isolates only physics failures.
            guard_bad=error.worlds
        q,v=self._state();bad=~(torch.isfinite(q).all(1)&torch.isfinite(v).all(1))
        if guard_bad:bad[torch.as_tensor(guard_bad,device=self.device)]=True
        if self.config.rollout_model=='M5':
            self.last_m5_diagnostics=self.sim.Diagnostics()
            finite=np.logical_and.reduce([np.isfinite(self.last_m5_diagnostics[k]) for k in ['r_p','r_d','r_c']])
            bad|=torch.as_tensor(~finite,device=self.device)
        if self.config.rollout_model=='M5':bad|=~torch.isfinite(wp.to_torch(self.sim._activation_array())).all(1)
        technical=bad.clone()
        if bad.any() and self.config.rollout_model=='M4':
            self.m4_bad_controls=getattr(self,'m4_bad_controls',[])+[getattr(self,'m4_update_pending',0)]
            now=getattr(self,'m4_update_pending',0);self.m4_bad_controls=[u for u in self.m4_bad_controls if u>=now-49]
            if len(self.m4_bad_controls)>=3 or int(bad.sum())>=.01*self.num_envs:
                write(OUT/'M4_STOP.json',dict(UTC=utc(),reason='frequent_local_nonfinite_controls',update=now,events_in_latest50=len(self.m4_bad_controls),worlds=torch.nonzero(bad).flatten().cpu().tolist()))
        if bad.any():
            ids=torch.nonzero(bad).flatten().cpu().numpy()
            assert self.auto_reset,'Masked training requires fresh episode reset after a numerical censor'
            q0,v0=q.detach().cpu().numpy().copy(),v.detach().cpu().numpy().copy();u0=self.sim.GetControl();peers=np.ones(self.num_envs,bool);peers[ids]=False
            if self.numerical_fault_callback:self.numerical_fault_callback(ids,q0,v0,u0)
            rows=self.bank_rows[ids];self.sim.ResetWorlds(ids,self.bank_q[rows],self.bank_v[rows],self.bank_u[rows]);self.sim.SetActivation(self.bank_act[rows],ids)
            command[torch.as_tensor(ids,device=self.device)]=torch.as_tensor(self.bank_u[rows],dtype=command.dtype,device=self.device)
            aq,av=self.sim.GetState();au=self.sim.GetControl()
            for left,right in [(aq,q0),(av,v0),(au,u0)]:np.testing.assert_array_equal(left[peers],right[peers])
            q,v=self._state()
            if not (torch.isfinite(q).all() and torch.isfinite(v).all()):raise FloatingPointError('Training local reset failed to restore finite state')
        self._target.copy_(command);self._steps+=1
        drop=wp.to_torch(self.task.isFailure(self.sim,out=self._outs['failure'])).clone()
        strict=wp.to_torch(self.task.isSuccess(self.sim,out=self._outs['success'],goals=self._goals_wp)).clone()&~drop&~technical
        wp.synchronize_device(str(self.device))
        boundary=dict(before=before,qpos=q.clone(),qvel=v.clone(),control=command.clone(),goals=self._goals.clone(),goal_ids=self.goal_ids.clone(),bank_rows=self.bank_rows.copy(),clock=self._steps.clone(),drop=drop,strict=strict,technical=technical)
        deadline=(self._steps>=500)&~drop;done=drop|deadline|technical
        if self.success_terminal:done|=strict
        ended=torch.nonzero(done).flatten()
        if ended.numel() and self.auto_reset:self._resetWorlds(ended.cpu().numpy());self.episodes_completed+=len(ended)
        return self._observe(),done,boundary

class MaskedGoalEnv(GoalEnv):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.valid_controls_per_world=torch.zeros(self.num_envs,dtype=torch.int64,device=self.device)
        self.invalid_controls_per_world=torch.zeros_like(self.valid_controls_per_world)
        self.totals.update(technical_censored_episodes=0,technical_censored_by_goal=[0]*20)

    def step(self,actions):
        raw,done,b=self.env.step(actions);self.boundary=b;r=feedback(b['before'],b['qpos'],b['qvel'],b['goals'],b['drop'],b['strict'])
        technical=b['technical'];r['strict']&=~technical;r['pose']&=~technical
        strict=r['strict'];first=strict&~self.strict_ever
        reward=r['reward']
        if self.reward_kind in ['arrival','arrival_dense','arrival_unclipped']:
            reward=reward-.064*4.95*strict.double()+self.first_bonus*first.double()
        if self.reward_kind=='arrival_unclipped':
            qb=b['before'][:,19:23].double();g=b['goals'][:,3:7].double()
            theta_before=2*torch.acos(((qb*g).sum(1)/(qb.norm(dim=1)*g.norm(dim=1))).abs().clamp(0,1))
            reward=reward-.064*r['parts']['progress']+.064*5*(theta_before-r['angle'])
        if self.reward_kind=='arrival_dense':
            # An alternative positive pose signal; all success gates unchanged.
            reward=reward+.064*(.5/(1.+r['angle'].square())+.25*torch.exp(-1000*r['position'].square()))
        if self.reward_kind=='potential_arrival':
            assert self.env.success_terminal
            from arrival_potential import feedback as arrival_feedback
            reward,shaping,impulse=arrival_feedback(b['before'],b['qpos'],b['goals'],first,done)
            r['parts']={key:torch.zeros_like(reward) for key in COMPONENTS};r['parts']['progress']=shaping/.064;r['parts']['joint_success']=impulse/.064;r['reward']=reward
        reward=reward.masked_fill(technical,0);r['reward']=r['reward'].masked_fill(technical,0)
        for key in r['parts']:r['parts'][key]=r['parts'][key].masked_fill(technical,0)
        self.valid_controls_per_world+=(~technical).long();self.invalid_controls_per_world+=technical.long()
        if technical.any():
            bad=torch.nonzero(technical).flatten();worlds=bad.cpu().tolist();goals=b['goal_ids'][bad].cpu().tolist()
            self.totals['technical_censored_episodes']+=len(worlds)
            for goal in goals:self.totals['technical_censored_by_goal'][goal]+=1
            append(self.output/'excluded_partial_episodes.jsonl',dict(UTC=utc(),update_pending=getattr(self,'current_update',None),rollout_attempt=getattr(self,'current_rollout_attempt',None),worlds=worlds,goal_ids=goals,bank_rows=b['bank_rows'][worlds].tolist(),length=self.length[bad].cpu().tolist(),partial_return=self.returns[bad].cpu().tolist(),known_prior_arrival=self.strict_ever[bad].cpu().tolist(),reason='Identified numerical physics: only invalid current transition and unfinished episode censored; physical parameters unchanged; no ordinary-failure exclusion',included_in_complete_episode_curve=False))
        if not torch.isfinite(reward).all():raise FloatingPointError('Nonfinite RL feedback')
        self.first_strict[first]=b['clock'][first];self.returns+=reward;self.pose_ever|=r['pose'];self.strict_ever|=strict;self.length+=1
        self.streak=torch.where(strict,self.streak+1,0);self.vector_steps+=1
        self.part_totals[:7]+=.064*torch.stack([r['parts'][k].sum() for k in COMPONENTS]);self.part_totals[7]+=(reward-r['reward']).sum()
        reset_ids=torch.nonzero(done).flatten();ids=reset_ids[~technical[reset_ids]]
        if len(ids):
            assert torch.equal(self.length[ids],b['clock'][ids]);gids=b['goal_ids'][ids]
            vals=torch.stack([ids.double(),gids.double(),b['clock'][ids].double(),self.strict_ever[ids].double(),self.pose_ever[ids].double(),b['drop'][ids].double(),self.returns[ids],strict[ids].double(),(self.streak[ids]>=150).double(),self.first_strict[ids].double()],1).cpu().numpy()
            for row in vals:
                w,g,l,s,p,d,ret,f,h,t=row;w=int(w);g=int(g)
                self.pending.append(dict(world=w,goal_id=g,bank_row=int(b['bank_rows'][w]),length=int(l),strict_arrival=int(s),pose_arrival=int(p),drop=int(d),return_=float(ret),final_strict=int(f),last150_strict=int(h),first_strict_step=int(t)))
                for key,val in [('episodes',1),('strict_arrivals',s),('pose_arrivals',p),('drops',d),('final_strict',f),('last150_strict',h)]:self.totals[key]+=int(val)
                self.totals['by_goal_episodes'][g]+=1;self.totals['by_goal_arrivals'][g]+=int(s)
            self.completed_episodes+=len(ids);self.outcomes['drops']+=int(b['drop'][ids].sum());hit=strict[ids] if self.env.success_terminal else torch.zeros_like(strict[ids]);self.outcomes['success_terminations']+=int(hit.sum());self.outcomes['deadlines']+=int(((b['clock'][ids]>=500)&~b['drop'][ids]&~hit).sum())
        if len(reset_ids):
            for a in [self.returns,self.pose_ever,self.strict_ever,self.length,self.streak]:a[reset_ids]=0
            self.first_strict[reset_ids]=-1
        self.history=torch.cat([self.history[:,1:],raw[:,None,:]],1) if self.history_frames>1 else raw[:,None,:].clone()
        if len(reset_ids):self.history[reset_ids]=raw[reset_ids,None,:].repeat(1,self.history_frames,1)
        ep=dict(drops=int((b['drop']&~technical).sum()),deadlines=int(((b['clock']>=500)&~b['drop']&~technical).sum()),strict_occupancy=float(strict.float().mean()),technical_invalid=int(technical.sum()))
        return self.get_observations(),reward.float(),done.long(),{'episode':ep,'technical_invalid':technical}

def make_masked_core(model,n,seed,initial='xy',split='train',physical_dr=True,mesh_dr=True,**kw):
    from runtime_unified_v2 import load_runtime
    load_runtime(P/'runtime_lock_v1.json');torch.set_num_threads(4);wp.init()
    bank_path=OUT/f'initialization_xy/{split}.npz' if initial=='xy' else BANK/f'banks_v3/{split}.npz'
    return MaskedGoalCore(model,n,seed,bank_path,split,physical_dr,mesh_dr,**kw)

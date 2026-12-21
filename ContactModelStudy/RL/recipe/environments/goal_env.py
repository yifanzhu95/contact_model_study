"""Fixed20 goals and arrival-first monitoring, without legacy two-goal patches."""
from workspace import *
import numpy as np, torch, warp as wp, csv
from types import SimpleNamespace
from tensordict import TensorDict
from rsl_rl.env import VecEnv
from ContactModelStudy.RL.TrainEnv import TrainEnv
from ContactModelStudy.RL.Config import EnvConfig
from ContactModelStudy.RL.MpcAligned import readback
from hold_env import feedback, COMPONENTS

class GoalCore(TrainEnv):
    def __init__(self,model,n,seed,bank_path,split='train',physical_dr=True,mesh_dr=True,mesh_indices=None,delta=.064,success_terminal=False,scene_role=None,physics_dt=.004,command_lead=None,constraint_capacity=None):
        assert constraint_capacity in [None,512]
        assert model!='M5' or constraint_capacity is None,'Reference NCP allocation is independent'
        self.constraint_capacity_request=constraint_capacity
        self.bank_path=Path(bank_path);self.bank_sha=sha(bank_path);self.split=split;self.assignment_seed=seed
        with np.load(bank_path,allow_pickle=False) as z:
            self.bank_q,self.bank_v,self.bank_u=[z[k].copy() for k in ['qpos','qvel','control']]
            self.bank_act=z['activation'].copy();assert self.bank_act.shape==(len(self.bank_q),16)
            self.candidate_ids=z['candidate_id'].copy();assert z['ready'].all(),'Unqualified bank rows must be addressed, not silently filtered'
        self.episode_index=np.full(n,-1,np.int64);self.bank_rows=np.zeros(n,np.int64);self.events=SimpleNamespace()
        self.physical_dr=physical_dr;self.mesh_dr=mesh_dr;self.requested_mesh_indices=mesh_indices;self.success_terminal=success_terminal
        self.episodes_completed=0
        assert physics_dt in [.001,.002,.004] and (model!='M5' or physics_dt==.004)
        self.physics_substeps=round(.064/physics_dt)
        cfg=EnvConfig(task_name='cube_reorient',rollout_model=model,num_envs=n,seed=seed,physics_dt=physics_dt,control_dt=.064,episode_steps=500,settle_s=0.,goal_difficulty=4,hand_acc='high',obj_acc='high',device='cuda:0')
        role=scene_role or ('eval' if model=='M5' else 'rollout')
        assert role in ['rollout','eval']
        super().__init__(cfg,task_role=role)
        from action_interface_v2 import install
        install(self,'tanh');self.codec.delta=delta
        assert command_lead in [None,.15,.35]
        self.command_lead=command_lead
        if command_lead is not None:
            # Only the existing codec's control-tick anti-windup branch. Keep
            # tanh/rate/physical substeps and all contact-model settings fixed.
            # This does not install the reference's per-substep live limiter.
            self.codec.spec=dict(self.codec.spec,lead=command_lead)
        with np.load(BANK/'goals20.npz',allow_pickle=False) as z:goals=np.stack([self.task.goalRow(q) for q in z['quaternion_wxyz']])
        self.goal_table=torch.as_tensor(goals,dtype=torch.float32,device=self.device)
        self.goal_ids=torch.zeros(n,dtype=torch.long,device=self.device)
        self.last_reset_evidence=None;self.fixed_cases=None;self.auto_reset=True
        self.isolate_evaluation_numerics=False;self.numerical_fault_callback=None
        assert self.task.SUCCESS_THRESHOLDS=={'pos':.02,'quat':.04,'vel':10.0}

    def _makeSimulator(self):
        from ContactModelStudy.Utils.ContactModelPresets import GetContactModelSim
        scene=self.task.getModelPath()
        if self.config.rollout_model=='M3':
            from m3_adapter import install
            install()
        if self.mesh_dr and self.config.rollout_model!='M5':
            import mesh_bank
            self.mesh_asset_dir=OUT/('mesh_assets_full' if self.task_role=='eval' else 'mesh_assets')
            if not (self.mesh_asset_dir/'manifest.json').exists():mesh_bank.compile_bank(scene,self.mesh_asset_dir)
            scene=self.mesh_asset_dir/'complete_nominal.xml'
        allocation={} if self.constraint_capacity_request is None else dict(njmax=self.constraint_capacity_request)
        if self.config.rollout_model=='M4':allocation.update(relaxation=1.0,xpbd_iterations=30)
        if self.config.rollout_model=='M5' and self.task_role=='rollout' and self.physical_dr:
            from m5_domain import builder_domains
            with builder_domains(self):
                return GetContactModelSim('M5',scene,N=self.num_envs,task=self.task,timestep=self.config.physics_dt,device='cuda:0',**allocation)
        return GetContactModelSim(self.config.rollout_model,scene,N=self.num_envs,task=self.task,timestep=self.config.physics_dt,device='cuda:0',**allocation)

    def _settle(self,q,v,u):
        if self.mesh_dr:
            import mesh_bank
            indices=self.requested_mesh_indices
            if indices is None:indices=np.random.default_rng(np.random.SeedSequence([20261121,self.assignment_seed,982])).integers(0,9,self.num_envs)
            self.mesh_details=mesh_bank.apply(self,indices)
        if self.config.rollout_model!='M5':
            if self.task_role=='eval':import dr_full_scene as dr_adapter_v1
            else:import dr_adapter_v1
            from domain_v1 import bank_for
            b=bank_for(self.config.rollout_model,'PGK' if self.physical_dr else 'C',self.num_envs,self.assignment_seed)
            if self.physical_dr:
                latent=np.random.default_rng(np.random.SeedSequence([20261121,self.assignment_seed,431])).uniform(.1,1.9,self.num_envs//2)
                b[:,1]=np.repeat(latent,2)
            dr_adapter_v1.apply(self,'ALL' if self.physical_dr else 'C',b)
            self.dr_details.pop('opposite_directions_paired',None)
            self.dr_details.update(goal_pairing='no world parity goals; domain samples repeated in adjacent pairs only',friction_multiplier_range=[.1,1.9] if self.physical_dr else [1.,1.])
        return self.bank_q.copy(),self.bank_v.copy()

    def _resetWorlds(self,ids):
        ids=np.asarray(ids,np.int64);self.episode_index[ids]+=1;rows=[];gids=[]
        for w in ids:
            e=int(self.episode_index[w]);tag={'train':1,'validation':2,'test':3,'diagnostic_grid':4}[self.split]
            rr=np.random.default_rng(np.random.SeedSequence([20261121,self.assignment_seed,tag,391,int(w),e]))
            rows.append(int(rr.integers(len(self.bank_q))))
            gr=np.random.default_rng(np.random.SeedSequence([20261121,self.assignment_seed,tag,829,int(w),e//20]))
            gids.append(int(gr.permutation(20)[e%20]))
        rows=np.asarray(rows);gids=np.asarray(gids)
        if self.fixed_cases is not None:rows=self.fixed_cases[0][ids];gids=self.fixed_cases[1][ids]
        q,v,u=self.bank_q[rows],self.bank_v[rows],self.bank_u[rows]
        self.sim.ResetWorlds(ids,q,v,u);self.sim.SetActivation(self.bank_act[rows],ids);aq,av=self.sim.GetState();au=self.sim.GetControl()
        errors=readback(aq[ids],av[ids],au[ids],q,v,u)
        self.last_reset_evidence=dict(ids=ids.copy(),rows=rows.copy(),goal_ids=gids.copy(),errors=errors)
        self.bank_rows[ids]=rows;idx=torch.as_tensor(ids,device=self.device)
        self.goal_ids[idx]=torch.as_tensor(gids,device=self.device);self._goals[idx]=self.goal_table[self.goal_ids[idx]]
        self._target[idx]=torch.as_tensor(u,dtype=torch.float32,device=self.device);self._steps[idx]=0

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
            if not self.isolate_evaluation_numerics:raise
            guard_bad=error.worlds
        q,v=self._state();bad=~(torch.isfinite(q).all(1)&torch.isfinite(v).all(1))
        if guard_bad:bad[torch.as_tensor(guard_bad,device=self.device)]=True
        if self.config.rollout_model=='M5':
            self.last_m5_diagnostics=self.sim.Diagnostics()
            finite=np.logical_and.reduce([np.isfinite(self.last_m5_diagnostics[k]) for k in ['r_p','r_d','r_c']])
            bad|=torch.as_tensor(~finite,device=self.device)
        technical=bad.clone()
        if bad.any():
            ids=torch.nonzero(bad).flatten().cpu().numpy()
            if not self.isolate_evaluation_numerics:
                error=LocalNumericalFault(ids.tolist());error.origin='post_control_nonfinite_physics';raise error
            assert not self.auto_reset,'Local case isolation is for fixed, non-relaunch evaluation only'
            q0,v0=q.detach().cpu().numpy().copy(),v.detach().cpu().numpy().copy();u0=self.sim.GetControl();peers=np.ones(self.num_envs,bool);peers[ids]=False
            if self.numerical_fault_callback:self.numerical_fault_callback(ids,q0,v0,u0)
            rows=self.bank_rows[ids];self.sim.ResetWorlds(ids,self.bank_q[rows],self.bank_v[rows],self.bank_u[rows]);self.sim.SetActivation(self.bank_act[rows],ids)
            command[torch.as_tensor(ids,device=self.device)]=torch.as_tensor(self.bank_u[rows],dtype=command.dtype,device=self.device)
            aq,av=self.sim.GetState();au=self.sim.GetControl()
            for left,right in [(aq,q0),(av,v0),(au,u0)]:np.testing.assert_array_equal(left[peers],right[peers])
            q,v=self._state()
            if not (torch.isfinite(q).all() and torch.isfinite(v).all()):raise FloatingPointError('Evaluation local reset failed to restore finite state')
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

class GoalEnv(VecEnv):
    def __init__(self,core,output,reward='R0',history=1,first_bonus=2.,privileged_critic=False,critic_phase=False):
        self.env=core;self.output=Path(output);self.reward_kind=reward;self.history_frames=history;self.first_bonus=first_bonus
        self.num_envs=core.num_envs;self.num_actions=16;self.device=core.device;self.max_episode_length=500;self.cfg=core.config.to_dict()
        self.privileged_critic=privileged_critic;self.critic_phase=critic_phase
        if privileged_critic:
            mesh=.95+.0125*getattr(core,'mesh_indices',np.full(core.num_envs,4))
            latent=np.column_stack([core.dr_bank,mesh]).astype(np.float32)
            self.domain_observation=torch.as_tensor(latent,device=self.device)
        n=self.num_envs;dev=self.device
        self.returns=torch.zeros(n,dtype=torch.float64,device=dev);self.pose_ever=torch.zeros(n,dtype=torch.bool,device=dev);self.strict_ever=torch.zeros_like(self.pose_ever)
        self.length=torch.zeros(n,dtype=torch.int64,device=dev);self.streak=torch.zeros_like(self.length);self.first_strict=torch.full_like(self.length,-1)
        self.part_totals=torch.zeros(8,dtype=torch.float64,device=dev);self.joint_speed_sum=torch.zeros(2,dtype=torch.float64,device=dev)
        self.totals=dict(episodes=0,strict_arrivals=0,pose_arrivals=0,drops=0,final_strict=0,last150_strict=0,by_goal_episodes=[0]*20,by_goal_arrivals=[0]*20)
        self.vector_steps=0;self.completed_episodes=0;self.outcomes={'drops':0,'deadlines':0,'success_terminations':0};self.pending=[];self.carry_censored=np.zeros(n,bool)
        core._diagnostic_reached=self.strict_ever
        raw,_=core.reset();self.history=raw[:,None,:].repeat(1,history,1).clone()
        self.file=(self.output/'learning_episodes.csv').open('x',newline='');self.writer=csv.DictWriter(self.file,fieldnames=['update','world','goal_id','bank_row','length','strict_arrival','pose_arrival','drop','return','final_strict','last150_strict','first_strict_step']);self.writer.writeheader()
    @property
    def episode_length_buf(self):return self.env._steps
    @episode_length_buf.setter
    def episode_length_buf(self,x):assert torch.equal(x,self.env._steps)
    def get_observations(self):
        obs={'policy':self.history.reshape(self.num_envs,-1)}
        if self.privileged_critic:obs['domain']=self.domain_observation
        if self.critic_phase:obs['phase']=self.strict_ever.float()[:,None]
        return TensorDict(obs,batch_size=[self.num_envs])
    def step(self,actions):
        raw,done,b=self.env.step(actions);self.boundary=b;r=feedback(b['before'],b['qpos'],b['qvel'],b['goals'],b['drop'],b['strict'])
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
        if not torch.isfinite(reward).all():raise FloatingPointError('Nonfinite RL feedback')
        self.first_strict[first]=b['clock'][first];self.returns+=reward;self.pose_ever|=r['pose'];self.strict_ever|=strict;self.length+=1
        self.streak=torch.where(strict,self.streak+1,0);self.vector_steps+=1
        self.part_totals[:7]+=.064*torch.stack([r['parts'][k].sum() for k in COMPONENTS]);self.part_totals[7]+=(reward-r['reward']).sum()
        ids=torch.nonzero(done).flatten()
        if len(ids):
            assert torch.equal(self.length[ids],b['clock'][ids]);gids=b['goal_ids'][ids]
            vals=torch.stack([ids.double(),gids.double(),b['clock'][ids].double(),self.strict_ever[ids].double(),self.pose_ever[ids].double(),b['drop'][ids].double(),self.returns[ids],strict[ids].double(),(self.streak[ids]>=150).double(),self.first_strict[ids].double()],1).cpu().numpy()
            for row in vals:
                w,g,l,s,p,d,ret,f,h,t=row;w=int(w);g=int(g)
                self.pending.append(dict(world=w,goal_id=g,bank_row=int(b['bank_rows'][w]),length=int(l),strict_arrival=int(s),pose_arrival=int(p),drop=int(d),return_=float(ret),final_strict=int(f),last150_strict=int(h),first_strict_step=int(t)))
                for key,val in [('episodes',1),('strict_arrivals',s),('pose_arrivals',p),('drops',d),('final_strict',f),('last150_strict',h)]:self.totals[key]+=int(val)
                self.totals['by_goal_episodes'][g]+=1;self.totals['by_goal_arrivals'][g]+=int(s)
            self.completed_episodes+=len(ids);self.outcomes['drops']+=int(b['drop'][ids].sum());hit=strict[ids] if self.env.success_terminal else torch.zeros_like(strict[ids]);self.outcomes['success_terminations']+=int(hit.sum());self.outcomes['deadlines']+=int(((b['clock'][ids]>=500)&~b['drop'][ids]&~hit).sum())
            for a in [self.returns,self.pose_ever,self.strict_ever,self.length,self.streak]:a[ids]=0
            self.first_strict[ids]=-1
        self.history=torch.cat([self.history[:,1:],raw[:,None,:]],1) if self.history_frames>1 else raw[:,None,:].clone()
        if len(ids):self.history[ids]=raw[ids,None,:].repeat(1,self.history_frames,1)
        ep=dict(drops=int(b['drop'].sum()),deadlines=int(((b['clock']>=500)&~b['drop']).sum()),strict_occupancy=float(strict.float().mean()))
        return self.get_observations(),reward.float(),done.long(),{'episode':ep}
    def commit_rows(self,update):
        for row in self.pending:
            r=dict(row);r['return']=r.pop('return_');r['update']=update;self.writer.writerow(r)
        summary=dict(episodes=len(self.pending),arrivals=sum(r['strict_arrival'] for r in self.pending));self.file.flush();self.pending=[];return summary
    def diagnostics(self):return dict(**self.totals,reward_component_totals={k:float(v) for k,v in zip([*COMPONENTS,'recipe_delta'],self.part_totals.cpu().tolist())})
    def close(self):self.file.close();self.env.close()

def make_core(model,n,seed,initial='xy',split='train',physical_dr=True,mesh_dr=True,**kw):
    from runtime_unified_v2 import load_runtime
    load_runtime(P/'runtime_lock_v1.json');torch.set_num_threads(4);wp.init()
    bank_path=OUT/f'initialization_xy/{split}.npz' if initial=='xy' else BANK/f'banks_v3/{split}.npz'
    return GoalCore(model,n,seed,bank_path,split,physical_dr,mesh_dr,**kw)

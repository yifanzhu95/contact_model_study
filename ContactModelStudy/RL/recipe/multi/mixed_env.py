"""Five persistent simulator pools, one ordinary RSL vector environment."""
from pathlib import Path
from types import SimpleNamespace
import copy,csv,os
import numpy as np
import torch
from tensordict import TensorDict
from rsl_rl.env import VecEnv
from workspace import append,write,utc,sha
from recipe_env import Core
from runtime_env import RuntimeEnv
from mixed_guard import MixedRuntimeGuard

MODELS=('M1','M2','M3','M4','M6')
ARMS={'M1':'PGK','M2':'PGK','M3':'PGK','M4':'PG','M6':'PGK'}


def summed(ds):
    out={}
    for k in ds[0]:
        vs=[d[k] for d in ds]
        if isinstance(vs[0],dict):out[k]=summed(vs)
        elif isinstance(vs[0],list):out[k]=np.asarray(vs).sum(0).tolist()
        elif isinstance(vs[0],(int,float)):out[k]=sum(vs)
    return out


class MixedCore:
    def __init__(self,envs):
        self.envs=envs;self.cores=[e.env for e in envs];self.num_envs=sum(c.num_envs for c in self.cores)
        self.device=self.cores[0].device;self.reference=True
        self.config=SimpleNamespace(rollout_model='MODEL_DR',physics_dt=.004)
    def _state(self):
        states=[c._state() for c in self.cores]
        return tuple(torch.cat([s[j] for s in states],0) for j in (0,1))
    def __getattr__(self,k):
        if k in ('_goals','_target','_steps','goal_ids','previous_action'):
            return torch.cat([getattr(c,k) for c in self.cores],0)
        if k in ('bank_rows','dr_bank'):
            return np.concatenate([getattr(c,k) for c in self.cores],0)
        raise AttributeError(k)


class MixedGuard:
    def __init__(self,env):self.env=env;self.guards=env.guards;self.graph=True
    def set_context(self,**context):
        self.context=context
        for sl,g in zip(self.env.slices,self.guards):
            selected={}
            for k,v in context.items():
                if k=='rng_before_action':selected[k]=v
                elif isinstance(v,TensorDict):selected[k]=v[sl]
                elif isinstance(v,(torch.Tensor,np.ndarray)) and v.ndim and v.shape[0]==self.env.num_envs:selected[k]=v[sl]
                else:selected[k]=v
            g.set_context(**selected)
    @property
    def latest_event(self):
        active=[(m,sl,g.latest_event) for m,sl,g in zip(self.env.pool_ids,self.env.slices,self.guards) if g.latest_event]
        if not active:return None
        out={key:[sl.start+w for _,sl,r in active for w in r[key]] for key in
             ('worlds','finite_envelope_worlds','nonfinite_physics_worlds','capacity_worlds')}
        out['by_model']={m:r for m,_,r in active}
        return out


class MixedEnv(VecEnv):
    def __init__(self,spec,out,counts,seed):
        self.output=Path(out);self.output.mkdir(parents=True,exist_ok=True)
        self.envs=[];self.guards=[];self.slices=[];self.pool_ids=[];self.model_labels=[];offset=0
        pools=[]
        for model in MODELS:
            n=counts[model];assert n>0 and n%2==0
            if model=='M3':
                from m3_mesh_partition import mesh_partitions
                pools.extend((model,f'M3_mesh{k}',len(ids),ids,k) for k,ids in mesh_partitions(n,seed))
            else:pools.append((model,model,n,None,None))
        for model,pool,n,world_ids,mesh_index in pools:
            dest=self.output/'models'/pool;dest.mkdir(parents=True,exist_ok=False)
            arm=os.environ.get('RL_DR_ARM');os.environ['RL_DR_ARM']=ARMS[model]
            try:
                child=copy.deepcopy(spec);child['training_model']=model
                if model=='M3':
                    from m3_mesh_partition import M3MeshCore
                    core=M3MeshCore(child,n,seed,world_ids,mesh_index)
                else:core=Core(child,'DR',n,seed)
                env=RuntimeEnv(core,dest)
            finally:
                if arm is None:os.environ.pop('RL_DR_ARM',None)
                else:os.environ['RL_DR_ARM']=arm
            if model=='M1':
                from m1_minimal_recovery_v1 import install
                class Events:
                    def append(_,record,dest=dest):
                        if record['cleared_nonfinite_force_entries']:
                            append(dest/'minimal_recovery_events.jsonl',dict(UTC=utc(),**record))
                install(core.sim,Events(),verify=True)
            else:
                from backend_reset import install
                class Events:
                    def append(_,record,dest=dest):append(dest/'minimal_recovery_events.jsonl',dict(UTC=utc(),**record))
                install(core.sim,Events())
            guard=MixedRuntimeGuard(core,dest)
            self.envs.append(env);self.guards.append(guard);self.slices.append(slice(offset,offset+n));offset+=n
            self.pool_ids.append(pool);self.model_labels.append(model)
            assert core.bank_sha==spec['initialization']['train_sha256']
            assert sha(core.task.getModelPath())==spec['physics']['train_scene_sha256']
            assert core.sim.mjm.na==16
            np.savez_compressed(dest/'domain_bank.npz',physical=core.dr_bank,
                mesh_indices=core.mesh_indices,**{f'readback_{k}':v for k,v in getattr(core,'dr_readback',{}).items()})
            write(dest/'domain_contract.json',dict(model=model,arm=ARMS[model],worlds=n,
                pool=pool,domain=core.dr_details,mesh=core.mesh_details,bank_sha256=core.bank_sha,
                task_scene_sha256=sha(core.task.getModelPath()),
                backend_config={k:v for k,v in vars(core.sim.config).items() if isinstance(v,(int,float,str,bool,type(None)))},
                persistent_domains=True,resampling_on_censor=False))
            print(f'POOL_READY {pool} {n}',flush=True)
        self.env=MixedCore(self.envs);self.guard=MixedGuard(self)
        self.num_envs=offset;self.device=self.env.device;self.num_actions=16;self.max_episode_length=500
        self.cfg=dict(self.envs[0].cfg,rollout_model='MODEL_DR',num_envs=offset)
        self.privileged_critic=False;self.reward_kind='R0';self.last_committed_by_model={}
        columns=['model','pool','world_local','world','goal_id','bank_row','length','strict_arrival',
                 'pose_arrival','drop','return','final_strict','last150_strict','first_strict_step','update']
        self.file=(self.output/'learning_episodes.csv').open('x',newline='')
        self.writer=csv.DictWriter(self.file,fieldnames=columns);self.writer.writeheader();self.file.flush()

    def __getattr__(self,k):
        if k in ('valid_controls_per_world','invalid_controls_per_world','returns','length','strict_ever','history'):
            return torch.cat([getattr(e,k) for e in self.envs],0)
        if k=='pending':
            return [dict(r,model=m,pool=pool,
                    world_local=int(e.env.layout_world_ids[r['world']]) if hasattr(e.env,'layout_world_ids') else r['world'],
                    world=r['world']+sl.start)
                    for m,pool,sl,e in zip(self.model_labels,self.pool_ids,self.slices,self.envs) for r in e.pending]
        if k=='vector_steps':return self.envs[0].vector_steps
        if k=='completed_episodes':return sum(e.completed_episodes for e in self.envs)
        if k=='outcomes':return summed([e.outcomes for e in self.envs])
        raise AttributeError(k)

    @property
    def episode_length_buf(self):return self.env._steps
    @episode_length_buf.setter
    def episode_length_buf(self,v):
        if not torch.equal(v,self.env._steps):raise ValueError('Episode ages must not be randomized')
    @property
    def current_update(self):return self.envs[0].current_update
    @current_update.setter
    def current_update(self,v):
        for e in self.envs:e.current_update=v;e.env.m4_update_pending=v
    @property
    def current_rollout_attempt(self):return self.envs[0].current_rollout_attempt
    @current_rollout_attempt.setter
    def current_rollout_attempt(self,v):
        for e in self.envs:e.current_rollout_attempt=v

    def get_observations(self):return torch.cat([e.get_observations() for e in self.envs],0)

    def step(self,actions):
        assert actions.shape==(self.num_envs,16)
        pieces=[e.step(actions[sl]) for e,sl in zip(self.envs,self.slices)]
        boundary={}
        for k in self.envs[0].boundary:
            vs=[e.boundary[k] for e in self.envs]
            boundary[k]=torch.cat(vs,0) if torch.is_tensor(vs[0]) else np.concatenate(vs,0)
        self.boundary=boundary
        obs=torch.cat([p[0] for p in pieces],0);reward=torch.cat([p[1] for p in pieces],0);done=torch.cat([p[2] for p in pieces],0)
        invalid=torch.cat([p[3]['technical_invalid'] for p in pieces],0)
        ep=dict(drops=sum(p[3]['episode']['drops'] for p in pieces),
                deadlines=sum(p[3]['episode']['deadlines'] for p in pieces),
                strict_occupancy=float(boundary['strict'].float().mean()),technical_invalid=int(invalid.sum()))
        return obs,reward,done,{'episode':ep,'technical_invalid':invalid}

    def commit_rows(self,update):
        rows=self.pending
        self.last_committed_by_model={m:dict(episodes=0,arrivals=0,return_sum=0.) for m in MODELS}
        for model,e in zip(self.model_labels,self.envs):
            part=e.pending
            d=self.last_committed_by_model[model]
            d['episodes']+=len(part);d['arrivals']+=sum(r['strict_arrival'] for r in part)
            d['return_sum']+=sum(r['return_'] for r in part)
            e.commit_rows(update)
        for r in rows:
            r=dict(r,update=update);r['return']=r.pop('return_');self.writer.writerow(r)
        self.file.flush()
        return dict(episodes=len(rows),arrivals=sum(r['strict_arrival'] for r in rows))

    def diagnostics(self):
        by={m:summed([e.diagnostics() for label,e in zip(self.model_labels,self.envs) if label==m]) for m in MODELS}
        for d in by.values():d['reward_global_scale']=self.envs[0].env.spec['reward']['global_scale']
        d=summed(list(by.values()));d['reward_global_scale']=self.envs[0].env.spec['reward']['global_scale']
        return dict(d,by_model=by)

    def close(self):
        if hasattr(self,'file'):self.file.close()
        for e in self.envs:e.close()

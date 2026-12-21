"""Official PPO operations/order, with update-boundary transactions and evidence.

Only the outer driver adds commit/recovery hooks. PPO/GAE/minibatches, reward,
normalization, task resets and the ordinary 16 physics substeps are unchanged.
"""
from campaign_paths import *
import argparse,copy,csv,random,time,traceback
import numpy as np
import torch
import warp as wp
from domain_v1 import make_core
from guard_v3 import Guard,LocalNumericalFault,arrays
from host_control_evidence_v1 import HostEvidenceHoldEnv
from learning_monitor import LearningRunner
from m2_interface import export_without_mode_change,live_training_state
from action_interface_v2 import install,PROFILES
from rsl_rl.runners.on_policy_runner import check_nan

def rng_get():return dict(torch=torch.get_rng_state(),cuda=torch.cuda.get_rng_state(),numpy=np.random.get_state(),python=random.getstate())
def rng_set(x):
 torch.set_rng_state(x['torch'].cpu());torch.cuda.set_rng_state(x['cuda'].cpu());np.random.set_state(x['numpy']);random.setstate(x['python'])
def metadata_rng(x):
 z=x['numpy_rng'];return dict(torch=x['torch_rng'],cuda=x['cuda_rng'],python=x['python_rng'],numpy=(z['kind'],np.asarray(z['keys'],np.uint32),z['position'],z['has_gauss'],z['cached_gaussian']))
def clone(x):
 if torch.is_tensor(x):return x.detach().clone()
 return copy.deepcopy(x)
def cpu(x):
 if torch.is_tensor(x):return x.detach().cpu().clone()
 if isinstance(x,dict):return {k:cpu(v) for k,v in x.items()}
 if isinstance(x,list):return [cpu(v) for v in x]
 if isinstance(x,tuple):return tuple(cpu(v) for v in x)
 return copy.deepcopy(x)
ENV_KEYS=['returns','pose_ever','strict_ever','length','streak','first_strict','part_totals','joint_speed_sum','totals','vector_steps','completed_episodes','outcomes','carry_censored']
CORE_KEYS=['_steps','_target','_goals','episode_index','bank_rows','episodes_completed']
LOGGER_KEYS=['cur_reward_sum','cur_episode_length','rewbuffer','lenbuffer','ep_extras','tot_timesteps','tot_time']
def take(o,keys):return {k:clone(getattr(o,k)) for k in keys if hasattr(o,k)}
@torch.inference_mode()
def put(o,data):
 for k,v in data.items():
  now=getattr(o,k,None)
  if torch.is_tensor(now):now.copy_(torch.as_tensor(v,device=now.device,dtype=now.dtype))
  elif isinstance(now,np.ndarray):now[:]=v
  else:setattr(o,k,clone(v))

class Env(HostEvidenceHoldEnv):
 def __init__(self,core,out):
  super().__init__(core,out);self.disk_writer=self.writer;self.pending=[];self.writer=self
  self.carry_censored=np.zeros(core.num_envs,dtype=bool)
  self.censored=(Path(out)/'carried_episode_censored.csv').open('x',newline='');self.cw=csv.writer(self.censored)
  self.cw.writerow(['world','sign','length','pose_arrival','strict_ever','drop','return','final_strict','last150_strict_lower_bound','postarrival_drop','first_strict_unknown'])
 def writerow(self,row):self.pending.append(row)
 def commit_rows(self):
  accepted=[];censored_count=0
  for row in self.pending:
   w=int(row[0])
   if self.carry_censored[w]:self.cw.writerow(row);self.carry_censored[w]=False;censored_count+=1
   else:self.disk_writer.writerow(row);accepted.append(row)
  self.file.flush();self.censored.flush();self.pending=[]
  summary={}
  for sign in (0,-1,1):
   rows=[r for r in accepted if not sign or int(r[1])==sign];n=len(rows)
   summary[str(sign)]=dict(n=n,pose_arrival=sum(int(r[3]) for r in rows),strict_arrival=sum(int(r[4]) for r in rows),drop=sum(int(r[5]) for r in rows),return_sum=sum(float(r[6]) for r in rows),final_strict=sum(int(r[7]) for r in rows),last150_strict=sum(int(r[8]) for r in rows))
  return dict(by_sign=summary,censored_count=censored_count)
 def step(self,actions):
  obs,r,d,e=super().step(actions)
  # Native successes denotes termination and is necessarily zero for this
  # hold task. Remove only that misleading log channel, never task signals.
  ep=dict(e.get('episode',{}));ep.pop('successes',None)
  ep.update(strict_occupancy=float(self.boundary['strict'].float().mean()),pose_occupancy=float(self.boundary['pose'].float().mean()))
  e=dict(e,episode=ep);return obs,r,d,e
 def close(self):self.censored.close();super().close()

class Transaction:
 def __init__(self,runner):
  self.r=runner;self.dev=[(a,wp.empty_like(a)) for _,a in arrays(runner.env.env.sim.d)]
 def capture(self):
  r=self.r;c=r.env.env
  for a,b in self.dev:wp.copy(b,a)
  self.alg=copy.deepcopy(r.alg.save());self.rng=rng_get()
  self.env=take(r.env,ENV_KEYS);self.core=take(c,CORE_KEYS);self.events=copy.deepcopy(vars(c.events));self.codec=take(c.codec,['calls','stats'])
  self.logger=take(r.logger,LOGGER_KEYS)
 def restore(self,bad):
  r=self.r;e=r.env;c=e.env
  for a,b in self.dev:wp.copy(a,b)
  r.alg.load(copy.deepcopy(self.alg),None,True);r.alg.storage.clear();r.alg.transition.clear();rng_set(self.rng)
  put(e,self.env);put(c,self.core);put(c.events,self.events);put(c.codec,self.codec);put(r.logger,self.logger);e.pending=[]
  wp.synchronize_device(c.sim.config.device)
  q,v=c.sim.GetState();u=c.sim.GetControl();peers=np.ones(c.num_envs,bool);peers[bad]=False
  if bad:
   append(r.output/'excluded_partial_episodes.jsonl',dict(UTC=utc(),worlds=bad,bank_rows=c.bank_rows[bad].tolist(),episode_index=c.episode_index[bad].tolist(),length=e.length[bad].cpu().tolist(),partial_return=e.returns[bad].cpu().tolist(),reason='Identified numerical fault only; never ordinary drop/low reward',included_in_complete_episode_curve=False))
   c._resetWorlds(np.asarray(bad,dtype=np.int64));ids=torch.as_tensor(bad,device=c.device)
   for k in ['returns','pose_ever','strict_ever','length','streak']:put(e,{k:torch.index_fill(getattr(e,k),0,ids,0)})
   e.first_strict[ids]=-1;e.carry_censored[bad]=False
   r.logger.cur_reward_sum[ids]=0;r.logger.cur_episode_length[ids]=0
  aq,av=c.sim.GetState();au=c.sim.GetControl()
  for a,b in [(aq,q),(av,v),(au,u)]:np.testing.assert_array_equal(a[peers],b[peers])
  return dict(peer_qvu_exact=True,all_visible_data_restored_before_local_reset=True,reset_worlds=bad,uncommitted_rollout_discarded=True,learning_and_four_RNG_restored=True,hidden_allocator_exact_replay_claim=False)

class Runner(LearningRunner):
 def __init__(self,*a,**kw):super().__init__(*a,**kw);self.norm0=None;self.start_offset=0
 def record_update(self,**kw):
  end=int(kw['it'])+1;assert end==self.completed_updates+1
  expected=self.norm0+(end-self.start_offset)*self.env.num_envs*32
  assert [float(m.obs_normalizer.count) for m in (self.alg.actor,self.alg.critic)]==[expected]*2
  if not all(np.isfinite(float(v)) for v in kw['loss_dict'].values()):raise FloatingPointError('Nonfinite PPO loss')
  for m in (self.alg.actor,self.alg.critic):
   assert m.training and m.obs_normalizer.training
   if not all(torch.isfinite(t).all() for t in m.state_dict().values()):raise FloatingPointError('Nonfinite learning state')
  for s in self.alg.optimizer.state.values():
   if not all(not torch.is_tensor(v) or torch.isfinite(v).all() for v in s.values()):raise FloatingPointError('Nonfinite Adam state')
  assert sorted({int(s['step']) for s in self.alg.optimizer.state.values()})==[end*40]
  self.completed_updates=end
  self.native_log(**kw)
 def persist(self):
  # Two rotating committed CPU bundles survive a poisoned CUDA context. Every
  # bundle pairs learning state and visible physical/episode state atomically.
  slot=self.completed_updates%2;folder=self.output/'commits';folder.mkdir(exist_ok=True)
  cp=folder/f'slot{slot}.pt';tmp=cp.with_suffix('.tmp.pt');self.save(tmp);tmp.replace(cp)
  c=self.env.env;q,v=c.sim.GetState()
  state=dict(qpos=q,qvel=v,control=c.sim.GetControl(),env=cpu(take(self.env,ENV_KEYS)),core=cpu(take(c,CORE_KEYS)),events=cpu(vars(c.events)),codec=cpu(take(c.codec,['calls','stats'])),logger=cpu(take(self.logger,LOGGER_KEYS)),rng=cpu(rng_get()))
  p=folder/f'slot{slot}_state.pt';t=p.with_suffix('.tmp.pt');torch.save(state,t);t.replace(p)
  write(self.output/'committed.json',dict(UTC=utc(),completed_updates=self.completed_updates,checkpoint=str(cp),checkpoint_sha256=sha(cp),state=str(p),state_sha256=sha(p),backend_hidden_state_saved=False,warmstarts_reinitialized_on_process_restart=True))
 def train(self,target,inject=False):
  e=self.env;c=e.env;self.alg.train_mode();self.logger.init_logging_writer();tx=Transaction(self)
  start_it=self.completed_updates;faults=0;injected=False
  while self.completed_updates<target:
   tx.capture();it=self.completed_updates;start=time.time()
   try:
    obs=e.get_observations().to(self.device)
    with torch.inference_mode():
     for step in range(32):
      actions=self.alg.act(obs);obs,rewards,dones,extras=e.step(actions.to(e.device))
      if inject and not injected and step==4:
       injected=True;raise LocalNumericalFault([2])
      if self.cfg.get('check_for_nan',True):check_nan(obs,rewards,dones)
      obs,rewards,dones=obs.to(self.device),rewards.to(self.device),dones.to(self.device)
      self.alg.process_env_step(obs,rewards,dones,extras)
      self.logger.process_env_step(rewards,dones,extras,None)
     stop=time.time();collect_time=stop-start;start=stop;self.alg.compute_returns(obs)
    losses=self.alg.update();stop=time.time();self.current_learning_iteration=it
    self.record_update(it=it,start_it=start_it,total_it=target,collect_time=collect_time,learn_time=stop-start,loss_dict=losses,learning_rate=self.alg.learning_rate,action_std=self.alg.get_policy().output_std,rnd_weight=None)
   except (LocalNumericalFault,FloatingPointError) as error:
    faults+=1;bad=error.worlds if isinstance(error,LocalNumericalFault) else []
    record=dict(UTC=utc(),update_not_committed=it+1,exception=str(error),synthetic_fixture=bool(inject and injected and faults==1),source='training_transaction',fault_index=faults)
    record.update(tx.restore(bad));append(self.output/'recoveries.jsonl',record)
    if faults>8:raise RuntimeError('Repeated numerical recovery limit for this attempt; defer this job and continue campaign') from error
    continue
   committed_episodes=e.commit_rows()
   record=dict(UTC=utc(),completed_updates=self.completed_updates,normalizer_counts=live_training_state(self)['normalizer_counts'],losses={k:float(v) for k,v in losses.items()},learning_rate=float(self.alg.learning_rate),collect_seconds=collect_time,learn_seconds=stop-start,episode_statistics=e.diagnostics(),complete_episode_batch=committed_episodes,action_diagnostics=c.codec.diagnostics(),vector_steps=e.vector_steps,recoveries=faults)
   append(self.output/'updates.jsonl',record);write(self.output/'progress.json',record);self.persist()
   added=self.completed_updates-(1000 if self.metadata['arm']!='Parent' else 0)
   milestones=([200,400,600,800] if self.metadata['fresh_parent'] else [100,250] if self.metadata['arm']!='Parent' else [])
   if added in milestones:
    export_without_mode_change(self,self.output/f'actor_u{self.completed_updates}.pt',dict(self.metadata,updates=self.completed_updates))
    self.save(self.output/f'checkpoint_u{self.completed_updates}.pt')
  return faults

def restore_visible(r,state):
 e=r.env;c=e.env
 assert 'activation' in state,'Missing calibrated actuator state'
 c.sim.ResetWorlds(np.arange(c.num_envs),state['qpos'],state['qvel'],state['control']);c.sim.SetActivation(state['activation'])
 put(c,state['core']);put(c.events,state['events']);put(c.codec,state['codec']);put(e,state['env']);put(r.logger,state['logger']);rng_set(state['rng'])
 q,v=c.sim.GetState();np.testing.assert_array_equal(q,state['qpos']);np.testing.assert_array_equal(v,state['qvel']);np.testing.assert_array_equal(c.sim.GetActivation(),state['activation'])

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--model',required=True,choices=['M1','M2','M6']);ap.add_argument('--seed',type=int,required=True);ap.add_argument('--arm',choices=['Parent','C','PG','PGK'],required=True);ap.add_argument('--mode',choices=['eager','graph'],required=True);ap.add_argument('--target',type=int,required=True);ap.add_argument('--parent',type=Path);ap.add_argument('--old-state',type=Path);ap.add_argument('--resume-state',type=Path);ap.add_argument('--output',type=Path,required=True);ap.add_argument('--qualification',action='store_true');ap.add_argument('--envs',type=int,default=8192);ap.add_argument('--inject',action='store_true');a=ap.parse_args()
 out=a.output;out.mkdir(parents=True,exist_ok=False);torch.set_num_threads(4);random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed)
 if not a.qualification:
  assert a.envs==8192
  assert a.mode==('eager' if a.arm=='Parent' and a.seed in (1009,2027,3037) else 'graph')
 core=env=runner=None;start=time.monotonic()
 try:
  core=make_core(a.model,a.arm,a.envs,a.seed,corners=a.qualification and a.arm!='Parent');install(core,'tanh');env=Env(core,out)
  cfg=json.loads((P/'M2_authoritative_contract.json').read_text())['runner_config']
  md=json.loads((P/'M2_authoritative_contract.json').read_text());md.pop('runner_config',None)
  md.update(cohort=N.name,seed=a.seed,model=a.model,arm=a.arm,profile='tanh',format='arrival_hold_action_v2',action=PROFILES['tanh'],speed_gate=10.0,execution_mode=a.mode,qualification=a.qualification,num_envs=a.envs,updates=a.target,source=str(Path(__file__)),source_sha256=sha(__file__),fresh_parent=a.arm=='Parent' and a.seed not in (1009,2027,3037),prefix_updates=0)
  random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed)
  runner=Runner(env,cfg,str(out/'logs'),'cuda:0',output=out,metadata=md)
  if a.parent:
   x=torch.load(a.parent,map_location='cpu',weights_only=False);pm=x['infos'];offset=int(pm['completed_updates']);assert pm['model']==a.model and pm['seed']==a.seed
   runner.load(str(a.parent),map_location='cuda:0');runner.completed_updates=offset;runner.current_learning_iteration=offset
   for key,mod in [('actor_state_dict',runner.alg.actor),('critic_state_dict',runner.alg.critic)]:
    for k,v in mod.state_dict().items():torch.testing.assert_close(v.cpu(),x[key][k],rtol=0,atol=0)
   md.update(prefix_updates=offset,parent_checkpoint=str(a.parent),parent_checkpoint_sha256=sha(a.parent),new_planned_updates=a.target-offset,old_recovery_provenance=pm.get('recovered_after_failure',False))
   rng_set(metadata_rng(pm))
  else:
   offset=0
  if a.resume_state:
   state=torch.load(a.resume_state,map_location='cpu',weights_only=False);restore_visible(runner,state)
   md.update(process_restart_visible_state_restored=True,physical_hidden_state_continuity_claimed=False)
  elif a.old_state:
   with np.load(a.old_state) as z:
    q,v,u=z['qpos'],z['qvel'],z['control'];core.sim.ResetWorlds(np.arange(a.envs),q,v,u)
    for key,k in [('steps','_steps'),('goals','_goals')]:getattr(core,k).copy_(torch.as_tensor(z[key],device=core.device))
    core._target.copy_(torch.as_tensor(u,device=core.device));core.bank_rows[:]=z['bank_rows'];env.length.copy_(core._steps)
    env.carry_censored[:]=z['steps']>0
   counts=np.zeros(a.envs,np.int64)
   for name in ('learning_episodes.csv','carried_episode_censored.csv'):
    p=a.old_state.parent/name
    if p.exists():
     for row in csv.DictReader(p.open()):counts[int(row['world'])]+=1
   if md.get('old_recovery_provenance'):
    original=P/'training_continuous_v1/M1_s2027_u800/learning_episodes.csv'
    for row in csv.DictReader(original.open()):counts[int(row['world'])]+=1
   core.episode_index[:]=counts
   aq,av=core.sim.GetState();np.testing.assert_array_equal(aq,q);np.testing.assert_array_equal(av,v)
   md.update(old800_visible_state_continued=True,backend_warmstarts_reinitialized=True,carried_episodes_censored=True,physical_hidden_state_continuity_claimed=False)
  runner.norm0=float(runner.alg.actor.obs_normalizer.count);runner.start_offset=offset
  if a.qualification and not a.old_state and not a.resume_state:core._steps.fill_(499);env.length.fill_(499)
  guard=Guard(core,out,a.mode)
  write(out/'restore_QA.json',dict(status='pass',UTC=utc(),completed_updates=offset,learning_tensors_exact=bool(a.parent),learning_RNG_restored=bool(a.parent),capture_state_restore=a.mode=='graph',old_state_sha256=sha(a.old_state) if a.old_state else None,resume_state_sha256=sha(a.resume_state) if a.resume_state else None,exact_physics_restart_claim=False))
  np.savez_compressed(out/'domain_bank.npz',bank=core.dr_bank,**core.dr_readback)
  write(out/'manifest.json',dict(metadata=md,runner_config=cfg,domain=core.dr_details,argv=sys.argv,UTC=utc()))
  (out/'updates.jsonl').touch(exist_ok=True)
  runner.persist();faults=runner.train(a.target,a.inject)
  export_without_mode_change(runner,out/'actor.pt',md);runner.save(out/f'checkpoint_complete_{a.target}.pt');env.save_unfinished(out/'final_state.npz')
  write(out/'result.json',dict(status='pass',UTC=utc(),metadata=md,completed_updates=runner.completed_updates,added_updates=a.target-offset,new_transitions=(a.target-offset)*a.envs*32,final=live_training_state(runner),actor_sha256=sha(out/'actor.pt'),checkpoint_sha256=sha(out/f'checkpoint_complete_{a.target}.pt'),elapsed_seconds=time.monotonic()-start,recoveries=faults,episode_statistics=env.diagnostics(),max_torch_allocated_bytes=torch.cuda.max_memory_allocated(),max_torch_reserved_bytes=torch.cuda.max_memory_reserved()))
 except BaseException:
  # Do not query a possibly poisoned context here. Committed CPU bundles and
  # pre-control host snapshots already exist; preserve the original traceback.
  write(out/'failure.json',dict(status='failed',UTC=utc(),traceback=traceback.format_exc(),completed_updates=runner.completed_updates if runner else None,last_committed=json.loads((out/'committed.json').read_text()) if (out/'committed.json').exists() else None))
  raise
 finally:
  if runner:runner.logger.stop_logging_writer()
  if env:env.close()
  elif core:core.close()
if __name__=='__main__':main()

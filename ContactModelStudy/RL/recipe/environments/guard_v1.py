"""Fixed16 physics launches with sticky checks at every physics boundary."""
from campaign_paths import *
from dataclasses import fields,is_dataclass
import numpy as np
import warp as wp
from substep_evidence_v1 import observe
class LocalNumericalFault(FloatingPointError):
 def __init__(self,worlds):self.worlds=list(map(int,worlds));super().__init__('Nonfinite physics in worlds '+str(self.worlds))
class CapacityFault(RuntimeError):pass
def arrays(o,prefix='data',seen=None):
 seen=set() if seen is None else seen
 if id(o) in seen:return []
 seen.add(id(o))
 if isinstance(o,wp.array):return [(prefix,o)] if o.size else []
 if is_dataclass(o):return sum([arrays(getattr(o,f.name),prefix+'.'+f.name,seen) for f in fields(o)],[])
 if isinstance(o,(list,tuple)):return sum([arrays(x,f'{prefix}.{i}',seen) for i,x in enumerate(o)],[])
 if isinstance(o,dict):return sum([arrays(x,f'{prefix}.{k}',seen) for k,x in o.items()],[])
 return []
@wp.kernel
def capacity(nacon:wp.array(dtype=int),nefc:wp.array(dtype=int),overflow:wp.array(dtype=int),limitc:int,limitr:int,first:wp.array(dtype=int),peaks:wp.array(dtype=int),k:int):
 w=wp.tid();c=nacon[0];r=nefc[w];bits=overflow[w]
 wp.atomic_max(peaks,0,c);wp.atomic_max(peaks,1,r)
 if (c>limitc or r>=limitr or bits!=0) and first[w]<0:first[w]=k
class Guard:
 def __init__(self,core,out,mode):
  self.core=core;self.sim=core.sim;self.d=core.sim.d;self.out=Path(out);self.mode=mode;self.control=0
  self.native=self.sim.Step_GPU;n=core.num_envs;device=self.sim.config.device
  self.first=wp.empty(n,dtype=int,device=device);self.flags=wp.zeros(n,dtype=int,device=device)
  self.capfirst=wp.empty(n,dtype=int,device=device);self.peaks=wp.zeros(2,dtype=int,device=device)
  self.last={k:wp.empty_like(getattr(self.d,k)) for k in ('qpos','qvel','qacc','qfrc_constraint')}
  self.graph=None
  if mode=='graph':
   inventory=arrays(self.d);saved=[(a,wp.clone(a)) for _,a in inventory]
   before={name:__import__('hashlib').sha256(a.numpy().tobytes()).hexdigest() for name,a in inventory}
   self.body();wp.synchronize_device(device)
   with wp.ScopedCapture(device=device) as cap:self.body()
   self.graph=cap.graph
   for a,b in saved:wp.copy(a,b)
   wp.synchronize_device(device)
   assert all(__import__('hashlib').sha256(a.numpy().tobytes()).hexdigest()==before[name] for name,a in inventory)
   write(self.out/'capture_restore_QA.json',dict(status='pass',arrays=len(inventory),all_visible_data_bytes_restored=True,hidden_allocator_bitwise_replay_certified=False))
   del saved
  self.sim.Step_GPU=self.step
 def observe(self,k):
  d=self.d
  wp.launch(observe,dim=self.core.num_envs,inputs=[d.qpos,d.qvel,d.qacc,d.qfrc_constraint,self.last['qpos'],self.last['qvel'],self.last['qacc'],self.last['qfrc_constraint'],self.first,self.flags,k],device=self.sim.config.device)
  wp.launch(capacity,dim=self.core.num_envs,inputs=[d.nacon,d.nefc,d.overflow,d.naconmax,d.njmax,self.capfirst,self.peaks,k],device=self.sim.config.device)
 def body(self):
  self.first.fill_(-1);self.flags.zero_();self.capfirst.fill_(-1);self.peaks.zero_();self.observe(0)
  for k in range(16):self.native(1);self.observe(k+1)
 def step(self,steps=1):
  if steps!=16 or self.sim._has_control_sequence:raise ValueError('Only unchanged ordinary fixed16 physics is supported')
  self.control+=1
  if self.graph is not None:wp.capture_launch(self.graph)
  else:self.body()
  bad=np.flatnonzero(self.first.numpy()>=0);cap=np.flatnonzero(self.capfirst.numpy()>=0)
  if len(bad) or len(cap):
   folder=self.out/'faults'/f'control{self.control:09d}';folder.mkdir(parents=True,exist_ok=False)
   np.savez(folder/'substep.npz',worlds=bad,capacity_worlds=cap,first=self.first.numpy(),flags=self.flags.numpy(),capacity_first=self.capfirst.numpy(),peaks=self.peaks.numpy(),**{f'last_finite_{k}':v.numpy()[bad] for k,v in self.last.items()})
   write(folder/'summary.json',dict(UTC=utc(),worlds=bad.tolist(),capacity_worlds=cap.tolist(),evidence_sha256=sha(folder/'substep.npz'),first_internal_solver_cause_known=False))
   if len(cap):raise CapacityFault('Intermediate physics capacity/overflow flag; no learning commit')
   raise LocalNumericalFault(bad)

"""Fixed-goal arrival plus holding; original joint success never terminates."""
from types import MethodType
from pathlib import Path
import csv
import numpy as np
import torch
from m2_interface import M2VecEnv

COMPONENTS=('progress','alive','linear_velocity','joint_success','angle_distance','position','drop')
def feedback(before,after,velocity,goals,drop,strict):
 qb,qa,g=[x.double() for x in (before,after,goals)]
 def angle(q):
  x,y=q[:,19:23],g[:,3:7];xn,yn=x.norm(dim=1),y.norm(dim=1)
  if (xn<1e-12).any() or (yn<1e-12).any():raise ValueError('Invalidquaternion')
  return 2*torch.acos(((x*y).sum(1)/(xn*yn)).abs().clamp(0,1))
 tb,ta=angle(qb),angle(qa);position=(qa[:,16:19]-g[:,:3]).norm(dim=1)
 orientation=1-(qa[:,19:23]*g[:,3:7]).sum(1).square()
 pose=(position<.02)&(orientation<.04)&~drop;strict=strict.bool()&~drop
 parts=dict(progress=5*(tb-ta).clamp(-.05,.05),alive=.02*(~drop).double(),linear_velocity=-.5*velocity[:,16:19].double().abs().sum(1),joint_success=5*strict.double(),angle_distance=-.02*ta,position=-20*position.square(),drop=-30*drop.double())
 return dict(pose=pose,strict=strict,reward=.064*sum(parts.values()),parts=parts,position=position,orientation=orientation,angle=ta)

def balanced_reset(core):
 from ContactModelStudy.Tasks.LeapReorient import quatMul,axisAngleQuat
 original=core._resetWorlds;rows=[]
 for sign in (-1,1):rows.append(core.task.goalRow(quatMul(core._goal_start,axisAngleQuat(np.array([1.,0,0]),sign*np.pi/2))))
 endpoints=torch.as_tensor(np.asarray(rows),device=core.device,dtype=torch.float32)
 def reset(instance,ids):
  original(ids);use=torch.as_tensor(np.asarray(ids),device=core.device,dtype=torch.long);instance._goals[use]=endpoints[use%2]
 core._resetWorlds=MethodType(reset,core)

class HoldEnv(M2VecEnv):
 def __init__(self,core,output):
  self.output=Path(output);self.before=None;self.boundary=None;self.calls=0;self.original_success=core._successForTermination
  self.totals=dict(episodes=0,pose_arrivals=0,strict_ever=0,drops=0,deadlines=0,postarrival_drops=0,final_strict=0,last150_strict=0,sign_episodes=[0,0],sign_strict=[0,0],controls=0)
  n=core.num_envs;dev=core.device
  self.returns=torch.zeros(n,dtype=torch.float64,device=dev);self.pose_ever=torch.zeros(n,dtype=torch.bool,device=dev);self.strict_ever=torch.zeros_like(self.pose_ever)
  self.length=torch.zeros(n,dtype=torch.int64,device=dev);self.streak=torch.zeros_like(self.length);self.first_strict=torch.full_like(self.length,-1)
  self.part_totals=torch.zeros(len(COMPONENTS),dtype=torch.float64,device=dev);self.joint_speed_sum=torch.zeros(2,dtype=torch.float64,device=dev)
  core._diagnostic_reached=self.strict_ever
  balanced_reset(core)
  def capture(instance,strict,drop):
   if self.before is None:raise RuntimeError('Missingprestepstate')
   q,v=instance._state();r=feedback(self.before,q,v,instance._goals,drop,strict)
   self.boundary=dict(**r,drop=drop.clone(),clock=instance._steps.clone(),goals=instance._goals.clone())
   self.original_success(strict,drop);self.calls+=1
   return torch.zeros_like(strict)
  core._successForTermination=MethodType(capture,core);super().__init__(core)
  self.file=(self.output/'learning_episodes.csv').open('x',newline='');self.writer=csv.writer(self.file)
  self.writer.writerow(['world','sign','length','pose_arrival','strict_ever','drop','return','final_strict','last150_strict','postarrival_drop','first_strict_step'])
 def step(self,actions):
  self.before=self.env._state()[0].clone();self.calls=0
  try:obs,native,done,extra=super().step(actions)
  finally:self.before=None
  if self.calls!=1:raise RuntimeError('Wrongfeedbackboundary')
  b=self.boundary;clock,drop,pose,strict=b['clock'],b['drop'],b['pose'],b['strict']
  if not torch.equal(done.bool(),drop|(clock>=500)):raise RuntimeError('Successmustnotterminate')
  reward=b['reward'].float()
  if not torch.isfinite(reward).all():raise FloatingPointError('Nonfiniteholdreward')
  first=strict&~self.strict_ever;self.first_strict[first]=clock[first]
  self.returns+=reward.double();self.pose_ever|=pose;self.strict_ever|=strict;self.length+=1
  self.streak=torch.where(strict,self.streak+1,0);self.totals['controls']+=1
  self.part_totals+=.064*torch.stack([b['parts'][k].sum() for k in COMPONENTS])
  ids=torch.nonzero(done).flatten()
  if ids.numel():
   if not torch.equal(self.length[ids],clock[ids]):raise RuntimeError('Episodelengthmismatch')
   values=torch.stack([ids.double(),(ids%2).double(),clock[ids].double(),self.pose_ever[ids].double(),self.strict_ever[ids].double(),drop[ids].double(),self.returns[ids],strict[ids].double(),(self.streak[ids]>=150).double(),(drop[ids]&self.strict_ever[ids]).double(),self.first_strict[ids].double()],1).cpu().numpy()
   for z in values:self.writer.writerow([int(z[0]),-1 if z[1]==0 else 1,int(z[2]),int(z[3]),int(z[4]),int(z[5]),round(float(z[6]),9),int(z[7]),int(z[8]),int(z[9]),int(z[10])])
   self.file.flush();self.totals['episodes']+=len(values);self.totals['pose_arrivals']+=int(self.pose_ever[ids].sum());self.totals['strict_ever']+=int(self.strict_ever[ids].sum())
   self.totals['drops']+=int(drop[ids].sum());self.totals['deadlines']+=int((~drop[ids]).sum());self.totals['postarrival_drops']+=int((drop[ids]&self.strict_ever[ids]).sum())
   self.totals['final_strict']+=int(strict[ids].sum());self.totals['last150_strict']+=int((self.streak[ids]>=150).sum())
   for sign in (0,1):
    mask=(ids%2)==sign;self.totals['sign_episodes'][sign]+=int(mask.sum());self.totals['sign_strict'][sign]+=int(self.strict_ever[ids[mask]].sum())
   self.returns[ids]=0;self.pose_ever[ids]=False;self.strict_ever[ids]=False;self.length[ids]=0;self.streak[ids]=0;self.first_strict[ids]=-1
  return obs,reward,done,extra
 def diagnostics(self):
  return dict(**self.totals,reward_component_totals={k:float(x) for k,x in zip(COMPONENTS,self.part_totals.cpu().tolist())})
 def save_unfinished(self,path):
  q,v=self.env.sim.GetState()
  np.savez_compressed(path,qpos=q,qvel=v,control=self.env.sim.GetControl(),goals=self.env._goals.cpu().numpy(),steps=self.env._steps.cpu().numpy(),bank_rows=self.env.bank_rows,learning_returns=self.returns.cpu().numpy(),pose_ever=self.pose_ever.cpu().numpy(),strict_ever=self.strict_ever.cpu().numpy())
 def close(self):
  self.env._successForTermination=self.original_success;self.file.close();super().close()

"""Static world-paired P/G/K domains; nominal frozen task and backend kernels."""
from common import *
from dataclasses import fields
import numpy as np
import warp as wp

def bank_for(model,arm,n,seed=3037,corners=False):
 assert model in ['M1','M2','M6'] and arm in ['C','P','G','K','ALL'] and n%2==0
 rng=np.random.default_rng(np.random.SeedSequence([20261117,seed,431]))
 latent=rng.uniform(size=(n//2,5));z=np.ones((n//2,5),np.float32)
 ranges=[(.8,1.2),(.8,1.2),(.95,1.05),(.008,.012) if model=='M1' else (.016,.024),(.8,1.2)]
 nominal=[1,1,1,.008 if model=='M1' else .02,1]
 active={'C':[],'P':[0,1],'G':[2],'K':[3,4],'ALL':list(range(5))}[arm]
 if corners:
  # Enumerate every joint endpoint combination of the active factors, repeat
  # where n permits, with each +/- direction pair sharing one exact domain.
  for j in range(n//2):
   for k,col in enumerate(active):latent[j,col]=float((j>>k)&1)
 for col,(lo,hi) in enumerate(ranges):z[:,col]=lo+(hi-lo)*latent[:,col] if col in active else nominal[col]
 return np.repeat(z,2,axis=0)

def expand(owner,n,names=None):
 changed=[]
 for f in fields(owner):
  if names is not None and f.name not in names:continue
  if isinstance(f.type,wp.array) and getattr(f.type,'shape',())[0]=='*':
   a=getattr(owner,f.name)
   if a.shape[0]==n:continue
   if a.shape[0]!=1:raise ValueError('Unexpected batching '+f.name)
   data=np.repeat(a.numpy(),n,axis=0)
   setattr(owner,f.name,wp.array(data,dtype=a.dtype,shape=(n,*a.shape[1:]),device=a.device));changed.append(f.name)
 return changed

def apply(core,arm,bank):
 import mujoco
 sim=core.sim;m=sim.m;h=sim.mjm;n=sim.N
 bank=np.asarray(bank,np.float32);assert bank.shape==(n,5) and np.isfinite(bank).all()
 obj=h.body('obj').id
 collision=(h.geom_contype!=0)|(h.geom_conaffinity!=0)
 handobj=np.flatnonzero(collision&(h.geom_bodyid!=0))
 boxes=np.flatnonzero(collision&(h.geom_bodyid!=0)&(h.geom_bodyid!=obj)&(h.geom_type==int(mujoco.mjtGeom.mjGEOM_BOX)))
 assert len(boxes)==24 and h.npair==0
 before={k:getattr(m,k).numpy().copy() for k in ['body_mass','body_inertia','body_subtreemass','body_invweight0','dof_invweight0','geom_size','geom_aabb','geom_rbound','geom_friction','geom_solref','geom_solimp']}
 materialized=[]
 if arm in ['P','ALL']:
  materialized+=expand(m,n);materialized+=['stat.'+k for k in expand(m.stat,n)]
  mass=m.body_mass.numpy();inertia=m.body_inertia.numpy();mass[:,obj]*=bank[:,0];inertia[:,obj]*=bank[:,0,None]
  m.body_mass.assign(mass);m.body_inertia.assign(inertia)
  friction=m.geom_friction.numpy();friction[:,handobj,0]*=bank[:,1,None];m.geom_friction.assign(friction)
  if core.config.rollout_model=='M6':from comfree_warp.mujoco_warp._src.io import set_const
  elif core.config.rollout_model=='M3':from comfree_warp_v1 import set_const
  else:from mujoco_warp._src.io import set_const
  set_const(m,sim.d)
 if arm in ['G','ALL']:
  materialized+=expand(m,n,{'geom_size','geom_aabb','geom_rbound'})
  sizes=m.geom_size.numpy();aabb=m.geom_aabb.numpy();radius=m.geom_rbound.numpy()
  sizes[:,boxes]*=bank[:,2,None,None];aabb[:,boxes,1]*=bank[:,2,None,None];radius[:,boxes]*=bank[:,2,None]
  m.geom_size.assign(sizes);m.geom_aabb.assign(aabb);m.geom_rbound.assign(radius)
 if arm in ['K','ALL']:
  materialized+=expand(m,n,{'geom_solref'})
  sol=m.geom_solref.numpy();sol[:,handobj,0]=bank[:,3,None];sol[:,handobj,1]=bank[:,4,None];m.geom_solref.assign(sol)
 wp.synchronize_device(sim.config.device)
 after={k:getattr(m,k).numpy().copy() for k in before}
 def broadcast(a):return np.broadcast_to(a,(n,*a.shape[1:]))
 for k in after:
  if not np.isfinite(after[k]).all():raise FloatingPointError('Nonfinite parameter '+k)
 np.testing.assert_allclose(broadcast(after['body_mass'])[:,obj],h.body_mass[obj]*bank[:,0],rtol=2e-6)
 np.testing.assert_allclose(broadcast(after['body_inertia'])[:,obj],h.body_inertia[obj]*bank[:,0,None],rtol=2e-6)
 np.testing.assert_allclose(broadcast(after['geom_size'])[:,boxes],h.geom_size[boxes][None]*bank[:,2,None,None],rtol=2e-6)
 for col in [0,1]:
  expect=bank[:,3+col,None] if arm in ['K','ALL'] else broadcast(before['geom_solref'])[:,handobj,col]
  np.testing.assert_allclose(broadcast(after['geom_solref'])[:,handobj,col],np.broadcast_to(expect,(n,len(handobj))),rtol=2e-6)
 np.testing.assert_array_equal(broadcast(after['geom_solimp']),broadcast(before['geom_solimp']))
 np.testing.assert_allclose(broadcast(after['geom_friction'])[:,handobj,0],h.geom_friction[handobj,0][None]*bank[:,1,None],rtol=2e-6)
 np.testing.assert_array_equal(broadcast(after['geom_friction'])[:,handobj,1:],broadcast(before['geom_friction'])[:,handobj,1:])
 if hasattr(core,'layout_partition_source_bank'):
  assert core.config.rollout_model=='M3'
  np.testing.assert_array_equal(bank,core.layout_partition_source_bank)
 else:
  for j in range(0,n,2):np.testing.assert_array_equal(bank[j],bank[j+1])
 details=dict(status='pass',model=core.config.rollout_model,arm=arm,num_envs=n,object_body_id=int(obj),columns=['mass_inertia_scale','sliding_friction_scale','hand_box_scale','solref_tau_seconds','solref_damping_ratio'],bank_sha256=__import__('hashlib').sha256(bank.tobytes()).hexdigest(),box_ids=boxes.tolist(),hand_object_collision_ids=handobj.tolist(),materialized_fields=materialized,static_per_world=True,opposite_directions_paired=True,derived_constants_recomputed=arm in ['P','ALL'],backend_specific_set_const=True,world_strides_nonzero=all(getattr(m,k).strides[0]>0 for k in materialized if not k.startswith('stat.')),readback_pass=True)
 # Parameter readbacks are sufficient to regenerate this complete static bank;
 # samples retain derived inertial values and collision bounds for independent QA.
 core.dr_bank=bank;core.dr_details=details;core.dr_readback={k:v for k,v in after.items()}
 return details

def make_dr_core(model,arm,n,seed=3037,corners=False):
 import paths
 from runtime_unified_v2 import load_runtime
 from ContactModelStudy.RL.Config import EnvConfig
 from ContactModelStudy.RL.MpcAligned import MpcAlignedEnv
 from action_transfer import install_action_transfer
 lock=load_runtime(paths.LOCK);b=bank_for(model,arm,n,seed,corners)
 class DRCore(MpcAlignedEnv):
  allowed_models=('M1','M2','M6');scene_role='rollout'
  def _settle(self,q0,v0,u0):
   apply(self,arm,b)
   return self.bank_q.copy(),self.bank_v.copy()
 cfg={**lock['contract']['environment'],'rollout_model':model,'num_envs':n,'seed':seed,'device':'cuda:0'}
 core=DRCore(EnvConfig(**cfg),P/'banks/train.npz',split='train');install_action_transfer(core,'baseline')
 assert core.task.SUCCESS_THRESHOLDS=={'pos':.02,'quat':.04,'vel':10.0}
 return core

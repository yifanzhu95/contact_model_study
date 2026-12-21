"""Read-only substep diagnostics: same physics calls, no bad-world filtering."""
from common import *
import numpy as np,warp as wp
@wp.kernel
def observe(q:wp.array2d(dtype=float),v:wp.array2d(dtype=float),a:wp.array2d(dtype=float),f:wp.array2d(dtype=float),lq:wp.array2d(dtype=float),lv:wp.array2d(dtype=float),la:wp.array2d(dtype=float),lf:wp.array2d(dtype=float),first:wp.array(dtype=int),flags:wp.array(dtype=int),step:int):
 w=wp.tid();bits=int(0)
 for j in range(q.shape[1]):
  if not wp.isfinite(q[w,j]):bits=bits|1
 for j in range(v.shape[1]):
  if not wp.isfinite(v[w,j]):bits=bits|2
  if not wp.isfinite(a[w,j]):bits=bits|4
  if not wp.isfinite(f[w,j]):bits=bits|8
 if bits!=0 and first[w]<0:first[w]=step;flags[w]=bits
 if bits==0 and first[w]<0:
  for j in range(q.shape[1]):lq[w,j]=q[w,j]
  for j in range(v.shape[1]):lv[w,j]=v[w,j];la[w,j]=a[w,j];lf[w,j]=f[w,j]
def install_substep_evidence(core,out):
 sim=core.sim;d=sim.d;original=sim.Step_GPU;control=0;out=Path(out)
 last={k:wp.empty_like(getattr(d,k)) for k in ['qpos','qvel','qacc','qfrc_constraint']}
 first=wp.empty(core.num_envs,dtype=wp.int32,device=sim.config.device);flags=wp.zeros(core.num_envs,dtype=wp.int32,device=sim.config.device)
 def call(step):wp.launch(observe,dim=core.num_envs,inputs=[d.qpos,d.qvel,d.qacc,d.qfrc_constraint,last['qpos'],last['qvel'],last['qacc'],last['qfrc_constraint'],first,flags,step],device=sim.config.device)
 def step(steps=1):
  nonlocal control
  if sim._has_control_sequence:raise ValueError('No control sequences in DR training')
  control+=1;first.fill_(-1);flags.zero_();call(0)
  for k in range(steps):original(1);call(k+1)
  indices=np.flatnonzero(first.numpy()>=0)
  if len(indices):
   folder=out/'substep_faults'/f'control{control:08d}';folder.mkdir(parents=True,exist_ok=False)
   values={f'last_finite_{k}':v.numpy()[indices] for k,v in last.items()}
   for k in ['qpos','qvel','qacc','qacc_warmstart','qfrc_constraint','qfrc_smooth','qM','qLD','efc_D','efc_aref','efc_force','efc_b']:
    if hasattr(d,k):
     value=getattr(d,k)
     if isinstance(value,wp.array) and value.shape and value.shape[0]==core.num_envs:values[k]=value.numpy()[indices]
   values.update(worlds=indices,first_bad_substep=first.numpy()[indices],first_bad_quantity_bits=flags.numpy()[indices],control=sim.GetControl()[indices])
   np.savez_compressed(folder/'evidence.npz',**values)
   write(folder/'summary.json',dict(UTC=utc(),control_number=control,worlds=indices.tolist(),first_bad_substeps=first.numpy()[indices].tolist(),quantity_bits=flags.numpy()[indices].tolist(),bit_legend={'1':'qpos','2':'qvel','4':'qacc','8':'constraint force'},evidence_sha256=sha(folder/'evidence.npz'),diagnostics_read_only=True,no_filtering_or_reset=True,first_bad_internal_solver_operation_proved=False))
 sim.Step_GPU=step
 return dict(profile='read_only_output_state_acceleration_force_per_physics_substep_v1',does_not_modify_physics_actions_or_PPO=True)

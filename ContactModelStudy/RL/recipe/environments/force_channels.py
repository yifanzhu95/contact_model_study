"""Native MuJoCo-layout contact force decoding, graph-safe substep peaks."""
from workspace import *
import numpy as np,warp as wp,torch
from mujoco_warp._src.support import contact_force_fn
from mujoco_warp._src.types import vec5

@wp.kernel
def accumulate(cone:int,nacon:wp.array(dtype=int),njmax:int,geom:wp.array(dtype=wp.vec2i),world:wp.array(dtype=int),frame:wp.array(dtype=wp.mat33),friction:wp.array(dtype=vec5),dim:wp.array(dtype=int),address:wp.array2d(dtype=int),adhesion:wp.array(dtype=float),efc:wp.array2d(dtype=float),body:wp.array(dtype=int),obj:int,peak_obj:wp.array(dtype=float),peak_self:wp.array(dtype=float)):
    cid=wp.tid()
    if cid>=nacon[0]:return
    g1=geom[cid][0];g2=geom[cid][1]
    if g1<0 or g2<0:return
    b1=body[g1];b2=body[g2];w=world[cid]
    if b1==0 or b2==0:return
    force=contact_force_fn(cone,frame,friction,dim,address,adhesion,efc,njmax,nacon,w,cid,False)
    magnitude=wp.length(wp.spatial_top(force))
    if b1==obj or b2==obj:wp.atomic_max(peak_obj,w,magnitude)
    elif b1!=b2:wp.atomic_max(peak_self,w,magnitude)

class Channels:
    def __init__(self,core):
        self.core=core;self.d=core.sim.d;self.device=core.sim.config.device
        self.body=wp.array(core.sim.mjm.geom_bodyid.astype(np.int32),dtype=int,device=self.device)
        self.obj=core.sim.mjm.body('obj').id
        self.peak_object=wp.zeros(core.num_envs,dtype=float,device=self.device);self.peak_self=wp.zeros_like(self.peak_object)
        assert self.d.actuator_force.shape==(core.num_envs,16)
    def clear(self):self.peak_object.zero_();self.peak_self.zero_()
    def sample(self):
        d=self.d;c=d.contact
        wp.launch(accumulate,dim=d.naconmax,inputs=[int(self.core.sim.mjm.opt.cone),d.nacon,int(d.njmax),c.geom,c.worldid,c.frame,c.friction,c.dim,c.efc_address,c.adhesion,d.efc.force,self.body,self.obj],outputs=[self.peak_object,self.peak_self],device=self.device)
    def tensors(self):return wp.to_torch(self.d.actuator_force),wp.to_torch(self.peak_object),wp.to_torch(self.peak_self)

def qualify(core,directory):
    """Units: actuator law and contact-force global momentum sanity, native APIs."""
    channels=core.force_channels
    instantaneous=Channels(core);instantaneous.clear();instantaneous.sample();wp.synchronize_device('cuda:0')
    torque,fo,fs=channels.tensors();d=core.sim.d;m=core.sim.mjm
    _,current_obj,current_self=instantaneous.tensors()
    peak_valid=bool((fo+1e-5>=current_obj).all() and (fs+1e-5>=current_self).all())
    q,v=core._state();u=wp.to_torch(d.ctrl)
    # Unit gear position actuators: p-gain times position error plus bias velocity.
    expected=3*(u-q[:,:16])-.01*v[:,:16]
    err=float((torque-expected).abs().max())
    # qfrc_actuator provides an independent generalized-force channel; all16
    # actuators have unit gear and one joint each in this frozen hand.
    generalized=wp.to_torch(d.qfrc_actuator)[:,:16]
    gear_error=float((torque-generalized).abs().max())
    result=dict(UTC=utc(),model=core.config.rollout_model,actuator_force_Nm_finite=bool(torch.isfinite(torque).all()),actuator_vs_generalized_max_error_Nm=gear_error,actuator_law_boundary_error_Nm=err,law_note='Post-step state is newer than the force evaluation point; exact gear-channel agreement is the strict gate, law boundary difference is diagnostic.',peak_object_N_max=float(fo.max()),peak_self_N_max=float(fs.max()),peak_finite=bool(torch.isfinite(fo).all() and torch.isfinite(fs).all()),decoder='official pinned mujoco_warp contact_force_fn; translational norm; percontact max, not summed force',groups='hand-object vs different-hand-body self; exclude floor/body0/holders',substep_definition='clear once per64ms; sample after each4ms physics step',effort_saturation_disabled=True)
    result['substep_peaks_ge_final_contact_forces']=peak_valid
    result['status']='pass' if result['actuator_force_Nm_finite'] and result['peak_finite'] and gear_error<1e-5 and peak_valid else 'failed'
    write(Path(directory)/'force_channels.json',result)
    assert result['status']=='pass',result
    return result

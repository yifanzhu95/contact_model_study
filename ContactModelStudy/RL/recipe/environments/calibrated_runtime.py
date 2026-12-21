"""Explicit calibrated actuator-state support in this campaign only."""
import numpy as np,warp as wp
from pathlib import Path

@wp.kernel
def scatter_act(ids:wp.array(dtype=wp.int32),src:wp.array2d(dtype=wp.float32),dst:wp.array2d(dtype=wp.float32)):
    r,j=wp.tid();dst[ids[r],j]=src[r,j]

@wp.kernel
def filtered_targets(ctrl:wp.array2d(dtype=wp.float32),act:wp.array2d(dtype=wp.float32),tau:wp.array(dtype=wp.float32),early:wp.array(dtype=wp.int32),
                     targets:wp.array(dtype=wp.int32),starts:wp.array(dtype=wp.int32),dt:float,out:wp.array(dtype=wp.float32)):
    n,j=wp.tid();old=act[n,j];new=ctrl[n,j]+(old-ctrl[n,j])*wp.exp(-dt/tau[j])
    out[starts[n]+targets[j]]=old
    if early[j]!=0:out[starts[n]+targets[j]]=new
    act[n,j]=new

@wp.kernel
def calibrated_effort(ctrl:wp.array2d(dtype=wp.float32),act:wp.array2d(dtype=wp.float32),tau:wp.array(dtype=wp.float32),
                      kp:wp.array(dtype=wp.float32),kv:wp.array(dtype=wp.float32),
                      q:wp.array(dtype=wp.float32),v:wp.array(dtype=wp.float32),
                      qmap:wp.array(dtype=wp.int32),dmap:wp.array(dtype=wp.int32),
                      qs:wp.array(dtype=wp.int32),ds:wp.array(dtype=wp.int32),dt:float,
                      force:wp.array(dtype=wp.float32),last:wp.array2d(dtype=wp.float32)):
    n,j=wp.tid()
    old=act[n,j]
    raw=kp[j]*(old-q[qs[n]+qmap[j]])-kv[j]*v[ds[n]+dmap[j]]
    bounded=wp.clamp(raw,-1.0,1.0)
    force[ds[n]+dmap[j]]=bounded
    last[n,j]=bounded
    act[n,j]=ctrl[n,j]+(old-ctrl[n,j])*wp.exp(-dt/tau[j])

def _set_activation(self,value,ids=None):
    if self.mjm.na==0:return
    device=self.config.device
    value=np.asarray(value,np.float32)
    if ids is None:ids=np.arange(self.N,dtype=np.int32)
    else:ids=np.asarray(ids,np.int32)
    if value.ndim==1:value=np.broadcast_to(value,(len(ids),self.mjm.na)).copy()
    assert value.shape==(len(ids),self.mjm.na) and np.isfinite(value).all()
    wp.launch(scatter_act,dim=value.shape,inputs=[wp.array(ids,dtype=wp.int32,device=device),wp.array(value,dtype=wp.float32,device=device)],outputs=[self._activation_array()],device=device)

def install():
    import ContactModelStudy.Simulators.Kamino as km
    from ContactModelStudy.Simulators.VectorizedMujoco import VectorizedMujoco
    from ContactModelStudy.Utils import ContactModelPresets as presets
    if getattr(presets,'_final70g_installed',False):return
    class CalibratedKamino(km.Kamino):
        def __init__(self,xml,sim_config=None,N=1):
            config=sim_config or km.KaminoConfig()
            if __import__('os').environ.get('RL_EVAL_WORLD')!='legacy':
                from dataclasses import replace
                config=replace(config,padmm_tolerance=1e-6,padmm_max_iterations=1000)
            super().__init__(xml,config,N)

        def _check_gains(self,targets):
            super()._check_gains(targets)
            if not self.mjm.na:return
            assert self.mjm.na==self.mjm.nu==16
            # The affine general actuators in the calibrated export encode PD.
            # Importer does not translate those to Newton targets automatically.
            columns=np.arange(self.N)[:,None]*self._nv_nw+targets[None,:]
            for attr,value in [('joint_target_mode',int(self._newton.JointTargetMode.EFFORT)),
                               ('joint_effort_limit',1.)]:
                data=getattr(self.model,attr).numpy();data[columns]=value;getattr(self.model,attr).assign(data)
            for attr,value in [('joint_target_ke',self.mjm.actuator_gainprm[:,0]),('joint_target_kd',-self.mjm.actuator_biasprm[:,2]),
                               ('joint_armature',self.mjm.dof_armature[:16]),('joint_damping',self.mjm.dof_damping[:16]),('joint_friction',self.mjm.dof_frictionloss[:16])]:
                arr=getattr(self.model,attr);data=arr.numpy();data[columns]=value[None,:];arr.assign(data)
                np.testing.assert_allclose(arr.numpy()[columns],np.broadcast_to(value,(self.N,16)),rtol=2e-6,atol=1e-8)
            np.testing.assert_allclose(self.mjm.actuator_forcerange,np.tile([-1,1],(16,1)))
            assert self.mjm.actuator_forcelimited.all() and not self.mjm.actuator_actearly.any()
        def _allocate(self):
            super()._allocate()
            self._last_effort=wp.zeros((self.N,self.mjm.nu),dtype=wp.float32,device=self.device)
            self._act=wp.zeros((self.N,self.mjm.na),dtype=wp.float32,device=self.device)
            if self.mjm.na:
                self._act_kp=wp.array(self.mjm.actuator_gainprm[:,0],dtype=wp.float32,device=self.device)
                self._act_kv=wp.array(-self.mjm.actuator_biasprm[:,2],dtype=wp.float32,device=self.device)
                self._act_tau=wp.array(self.mjm.actuator_dynprm[:,0],dtype=wp.float32,device=self.device)
                self._act_early=wp.array(self.mjm.actuator_actearly.astype(np.int32),dtype=wp.int32,device=self.device)
        def _activation_array(self):return self._act
        def GetActivation(self):return self._act.numpy() if self.mjm.na else np.zeros((self.N,16),np.float32)
        SetActivation=_set_activation
        def _solveStep(self):
            if not self.mjm.na:return super()._solveStep()
            # MJCF affine general actuator: explicit bounded effort, not an
            # additional implicit Newton position servo. actearly=false.
            wp.launch(calibrated_effort,dim=(self.N,self.nu),inputs=[self.ctrl_wp,self._act,self._act_tau,self._act_kp,self._act_kv,
                self.state_0.joint_q,self.state_0.joint_qd,self._q_dst,self._d_dst,
                self.model.joint_coord_world_start,self.model.joint_dof_world_start,float(self.config.timestep)],
                outputs=[self.control.joint_f,self._last_effort],device=self.device)
            self.state_0.clear_forces()
            if self._collision is not None:self._collision.collide(self.state_0,self._contacts)
            self.solver.step(self.state_0,self.state_1,self.control,self._contacts,self.config.timestep)
            self.state_0.assign(self.state_1)
            contacts=self.solver._contacts_kamino
            if contacts is not None:
                wp.launch(km._peak_kernel,dim=self.N,inputs=[contacts.world_active_contacts],outputs=[self._contact_peak],device=self.device)
    # M2 already integrates act in native MJWarp. Expose it for atomic reset/save.
    VectorizedMujoco._activation_array=lambda self:self.d.act
    VectorizedMujoco.GetActivation=lambda self:self.d.act.numpy() if self.mjm.na else np.zeros((self.N,16),np.float32)
    VectorizedMujoco.SetActivation=_set_activation
    original=presets._simulatorClasses
    def backend(name):
        if name=='kamino':return CalibratedKamino,km.KaminoConfig
        return original(name)
    presets._simulatorClasses=backend;presets._final70g_installed=True


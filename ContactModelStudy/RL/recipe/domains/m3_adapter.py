"""M3 backend layout adapter and effective K readback, with unchanged contact law."""
from workspace import *
import numpy as np,warp as wp

def install():
    from ContactModelStudy.Simulators.ComFree import ComFree
    from ContactModelStudy.Simulators.VectorizedMujoco import _zero_rows_kernel
    if getattr(ComFree,'_six_layout_installed',False):return
    def reset(self,mask):self._cfw.reset_data(self.m,self.d,mask)
    def extra(self,ids):
        for a in [self.d.qvel_smooth_pred,self.d.qfrc_total,self.d.efc.efc_dist,self.d.efc.efc_mass]:
            wp.launch(_zero_rows_kernel,dim=(ids.shape[0],a.shape[1]),inputs=[ids,a],device=self.config.device)
    ComFree._resetData=reset;ComFree._resetExtraState=extra;ComFree._six_layout_installed=True

def apply(core,bank):
    import dr_adapter_v1 as dr
    # The v1 model/data must use its own set_const kernels, rather than M2's.
    original=dr.apply
    # Reuse exact P/G formulas; nominal K in this call because M3 ignores solref.
    neutral=bank.copy();neutral[:,3:]=[.02,1.]
    result=original(core,'ALL' if core.physical_dr else 'C',neutral)
    # set_const above is backend-selected in the isolated adapter copy.
    stiffness=float(core.sim.config.stiffness)*(bank[:,3]/.02 if core.physical_dr and core.dr_arm=='PGK' else np.ones(len(bank)))
    damping=float(core.sim.config.damping)*(bank[:,4] if core.physical_dr and core.dr_arm=='PGK' else np.ones(len(bank)))
    for name,value in [('comfree_stiffness',stiffness),('comfree_damping',damping)]:
        setattr(core.sim.m,name,wp.array(np.asarray(value,np.float32),dtype=wp.float32,device=core.sim.config.device))
        np.testing.assert_allclose(getattr(core.sim.m,name).numpy(),value,rtol=2e-6)
    core.dr_bank=bank.copy()
    result.update(model='M3',effective_K_fields=['comfree_stiffness','comfree_damping'],K_support_relative=[.8,1.2],K_nominal=[float(core.sim.config.stiffness),float(core.sim.config.damping)],solref_randomization_used=False,actual_K_readback_pass=True)
    result['bank_sha256']=__import__('hashlib').sha256(bank.tobytes()).hexdigest()
    result['columns']=['mass_inertia_scale','sliding_friction_scale','hand_box_scale','stiffness_scale_times0.02','damping_scale']
    core.dr_details=result;core.dr_readback.update(comfree_stiffness=np.asarray(stiffness),comfree_damping=np.asarray(damping))

@wp.kernel
def capacity_without_native_bits(nacon:wp.array(dtype=int),nefc:wp.array(dtype=int),limitc:int,limitr:int,first:wp.array(dtype=int),peaks:wp.array(dtype=int),k:int):
    w=wp.tid();c=nacon[0];r=nefc[w]
    wp.atomic_max(peaks,0,c);wp.atomic_max(peaks,1,r)
    if (c>limitc or r>=limitr) and first[w]<0:first[w]=k

from guard_v1 import Guard as BaseGuard,observe
class M3Guard(BaseGuard):
    def __init__(self,core,out):
        extras=[core.sim.d.qvel_smooth_pred,core.sim.d.qfrc_total,core.sim.d.efc.efc_dist,core.sim.d.efc.efc_mass]
        saved=[(a,wp.clone(a)) for a in extras]
        super().__init__(core,out,'graph')
        for a,b in saved:wp.copy(a,b)
        wp.synchronize_device(core.sim.config.device)
        assert all(np.array_equal(a.numpy(),b.numpy(),equal_nan=True) for a,b in saved)
        write(Path(out)/'M3_guard_layout_QA.json',dict(status='pass',backend_data_module=type(core.sim.d).__module__,native_overflow_bitfield_available=False,hard_capacity_rule='nacon>naconmax OR nefc>=njmax',all_four_dynamic_ComFree_scratch_arrays_restored=True,activation_substep_observed=True,source_sha256=sha(__file__)))
    def observe(self,k):
        d=self.d
        wp.launch(observe,dim=self.core.num_envs,inputs=[d.qpos,d.qvel,d.qacc,d.qfrc_constraint,self.last['qpos'],self.last['qvel'],self.last['qacc'],self.last['qfrc_constraint'],self.first,self.flags,k],device=self.sim.config.device)
        wp.launch(capacity_without_native_bits,dim=self.core.num_envs,inputs=[d.nacon,d.nefc,d.naconmax,d.njmax,self.capfirst,self.peaks,k],device=self.sim.config.device)
        from recipe_env import check_activation
        if 'activation' not in self.last:self.last['activation']=wp.empty_like(d.act)
        wp.launch(check_activation,dim=self.core.num_envs,inputs=[d.act,self.last['activation'],self.first,self.flags,k],device=self.sim.config.device)

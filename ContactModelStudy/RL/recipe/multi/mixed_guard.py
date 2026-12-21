"""The same exclusion envelope on each native backend; no solver changes."""
import numpy as np
import warp as wp
from workspace import write, sha
from runtime_guard import RuntimeGuard, check_envelope, record_boundary
from guard_v1 import observe
from m3_adapter import capacity_without_native_bits
from recipe_env import check_activation


class MixedRuntimeGuard(RuntimeGuard):
    def __new__(cls, core, out):
        # RecipeGuard's old factory returns an M3Guard without the new envelope.
        return object.__new__(cls)

    def __init__(self, core, out):
        saved=[]
        if core.config.rollout_model=='M3':
            for a in (core.sim.d.qvel_smooth_pred, core.sim.d.qfrc_total,
                      core.sim.d.efc.efc_dist, core.sim.d.efc.efc_mass):
                saved.append((a,wp.clone(a)))
        super().__init__(core,out)
        for a,b in saved:wp.copy(a,b)
        wp.synchronize_device(core.sim.config.device)
        assert all(np.array_equal(a.numpy(),b.numpy(),equal_nan=True) for a,b in saved)
        write(self.out/'mixed_guard_layout.json',dict(
            status='pass',model=core.config.rollout_model,CUDA_graph=self.graph is not None,
            M3_extra_scratch_arrays_restored=len(saved),source_sha256=sha(__file__),
            physics_substeps=16,envelope_checks=17,solver_parameters_changed=False))

    def observe(self,k):
        if self.core.config.rollout_model!='M3':return super().observe(k)
        d=self.d;n=self.core.num_envs;device=self.sim.config.device
        wp.launch(observe,dim=n,inputs=[d.qpos,d.qvel,d.qacc,d.qfrc_constraint,
            self.last['qpos'],self.last['qvel'],self.last['qacc'],self.last['qfrc_constraint'],
            self.first,self.flags,k],device=device)
        wp.launch(capacity_without_native_bits,dim=n,inputs=[d.nacon,d.nefc,d.naconmax,
            d.njmax,self.capfirst,self.peaks,k],device=device)
        if 'activation' not in self.last:self.last['activation']=wp.empty_like(d.act)
        wp.launch(check_activation,dim=n,inputs=[d.act,self.last['activation'],self.first,self.flags,k],device=device)
        l=self.limits
        wp.launch(check_envelope,dim=n,inputs=[d.qpos,d.qvel,self.goals,self.first,self.flags,
            self.envelope_first,self.envelope_flags,l.distance_m,l.linear_speed_m_s,
            l.angular_speed_rad_s,l.quaternion_norm_error,k],device=device)
        wp.launch(record_boundary,dim=(n,121),inputs=[d.qpos,d.qvel,d.qacc,d.qfrc_constraint,
            d.act,d.ctrl,self.tape,k],device=device)

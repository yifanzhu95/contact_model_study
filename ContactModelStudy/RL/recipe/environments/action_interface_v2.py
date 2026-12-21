"""Native-compatible reference delta actions; no physical model modification.

The live lead window is followed by the unchanged native control range. If q
lies outside that range, the range takes priority and a 0.15 bound is not claimed.
This compatibility choice is explicit, unlike the old infeasible intersection.
"""
import torch
import warp as wp

PROFILES={'tanh':dict(transform='tanh',delta=.064,lead=None),
          'clip':dict(transform='hardclip',delta=1/24,lead=None),
          'clip_lead015':dict(transform='hardclip',delta=1/24,lead=.15),
          'clip_rate_lead015':dict(transform='hardclip',delta=(1/24)*(.064/.05),lead=.15),
          'clip_lead035':dict(transform='hardclip',delta=1/24,lead=.35)}

class Codec:
    def __init__(self,original,core,profile):
        self.lower,self.upper=original.lower,original.upper
        self.spec=PROFILES[profile];self.delta=self.spec['delta'];self.core=core
        self.ids=core.encoder.q_ids;self.calls=0
        self.stats=torch.zeros((2,8),dtype=torch.float64,device=core.device)
        self.default_phase=torch.zeros(core.num_envs,dtype=torch.bool,device=core.device)
    def decode(self,action,previous):
        if not torch.isfinite(action).all():raise FloatingPointError('Nonfinite action')
        a=torch.tanh(action) if self.spec['transform']=='tanh' else action.clamp(-1,1)
        target=previous+self.delta*a
        q,velocity=self.core._state();q=q[:,self.ids]
        proposed=target
        lead=self.spec['lead']
        if lead is not None:
            target=q+(target-q).clamp(-lead,lead)
        projected=target
        target=torch.maximum(torch.minimum(target,self.upper),self.lower)
        phase=getattr(self.core,'_diagnostic_reached',self.default_phase)
        for k in (0,1):
            mask=(phase==bool(k))[:,None]
            self.stats[k,0]+=mask.sum()*16
            self.stats[k,1]+=((action.abs()>1)&mask).sum()
            if lead is not None:self.stats[k,2]+=(((proposed-q).abs()>lead)&mask).sum()
            self.stats[k,3]+=((projected!=target)&mask).sum()
            self.stats[k,4]+=(action.abs()*mask).double().sum()
            self.stats[k,5]+=((target-previous).abs()*mask).double().sum()
            self.stats[k,6]+=((target-q).abs()*mask).double().sum()
            self.stats[k,7]+=(velocity[:,:16].abs()*mask).double().sum()
        self.calls+=1
        return target
    def diagnostics(self):
        values=self.stats.cpu().tolist();rows={}
        for name,z in zip(('before_first_joint_success','after_first_joint_success'),values):
            n=z[0];rows[name]=dict(joint_command_samples=int(n),raw_clip_samples=int(z[1]),lead_projected_samples=int(z[2]),range_projected_samples=int(z[3]),raw_clip_fraction=z[1]/n if n else None,lead_projected_fraction=z[2]/n if n else None,mean_abs_raw=z[4]/n if n else None,mean_abs_endpoint_change=z[5]/n if n else None,mean_abs_command_lead=z[6]/n if n else None,mean_abs_actual_joint_velocity=z[7]/n if n else None)
        return dict(decode_calls=self.calls,profile=self.spec,phase_record_available=hasattr(self.core,'_diagnostic_reached'),phases=rows)

@wp.kernel
def _live(endpoint:wp.array2d(dtype=float),qpos:wp.array2d(dtype=float),
          ids:wp.array(dtype=int),lower:wp.array(dtype=float),upper:wp.array(dtype=float),
          lead:float,ctrl:wp.array2d(dtype=float),stats:wp.array(dtype=wp.int64)):
    w,j=wp.tid();q=qpos[w,ids[j]]
    u=q+wp.clamp(endpoint[w,j]-q,-lead,lead)
    emitted=wp.clamp(u,lower[j],upper[j]);ctrl[w,j]=emitted
    wp.atomic_add(stats,0,wp.int64(1))
    if wp.abs(emitted-q)>lead+1.e-5:wp.atomic_add(stats,1,wp.int64(1))

class LiveLead:
    def __init__(self,core,lead):
        self.sim=core.sim;self.lead=lead;self.original_set=self.sim.SetControl;self.original_step=self.sim.Step_GPU
        self.ctrl=self.sim.DeviceState().ctrl;self.qpos=self.sim.DeviceState().qpos
        self.endpoint=wp.empty_like(self.ctrl)
        self.ids=wp.array(core.encoder.q_ids.cpu().numpy(),dtype=wp.int32,device=self.ctrl.device)
        self.lower=wp.from_torch(core.codec.lower.contiguous());self.upper=wp.from_torch(core.codec.upper.contiguous())
        self.stats=wp.zeros(2,dtype=wp.int64,device=self.ctrl.device)
        self.calls=0;self.emitted_substeps=0;self.pending=False
    def set_control(self,u):
        if self.pending:raise RuntimeError('Unfinished previous control')
        self.original_set(u);wp.copy(self.endpoint,self.ctrl);self.pending=True
    def step(self,steps=1):
        if steps!=16 or not self.pending or self.sim._has_control_sequence:raise ValueError('Require ordinary16substeps')
        for k in range(16):
            wp.launch(_live,dim=self.ctrl.shape,inputs=[self.endpoint,self.qpos,self.ids,self.lower,self.upper,self.lead],outputs=[self.ctrl,self.stats],device=self.ctrl.device)
            self.original_step(1);self.emitted_substeps+=1
        self.calls+=1;self.pending=False
    def describe(self):
        values=self.stats.numpy()
        return dict(controls=self.calls,physics_substeps=self.emitted_substeps,
                    joint_substep_checks=int(values[0]),range_priority_lead_exceptions=int(values[1]),
                    pending=self.pending,emission_priority='unchanged native actuator range over infeasible lead window')

def install(core,profile):
    core.codec=Codec(core.codec,core,profile);core.encoder.codec=core.codec
    controller=None
    if PROFILES[profile]['lead'] is not None:
        controller=LiveLead(core,PROFILES[profile]['lead'])
        core.sim.SetControl=controller.set_control;core.sim.Step_GPU=controller.step
    return controller

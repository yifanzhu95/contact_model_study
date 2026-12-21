"""Qualify an unchanged Kamino16-substep call under CUDA graph replay.

No solver settings change. A failed capture is recorded and the next fresh
evaluator process uses eager stepping. Numerical-repeat bounds are explicit;
neither graph nor eager is claimed bitwise deterministic over long contacts.
"""
from workspace import *
import numpy as np,warp as wp,time,traceback,hashlib
from dataclasses import asdict

def qualification_identity(core,profile):
    # Receipt reuse must bind the actual world, model, numerical solver and
    # implementation. This changes bookkeeping only, never solver settings.
    model=hashlib.sha256()
    for name in ['body_mass','body_inertia','geom_friction','geom_size','geom_pos','geom_quat',
                 'geom_type','geom_dataid','mesh_vert','mesh_face',
                 'dof_armature','dof_damping','dof_frictionloss','actuator_gainprm',
                 'actuator_biasprm','actuator_dynprm','actuator_forcerange']:
        value=np.ascontiguousarray(getattr(core.sim.mjm,name))
        model.update(name.encode());model.update(str((value.dtype.str,value.shape)).encode());model.update(value.tobytes())
    identity=dict(world=os.environ.get('RL_EVAL_WORLD','unspecified'),envs=core.num_envs,
        command_profile=profile,substeps=16,bank_sha256=core.bank_sha,
        model_values_sha256=model.hexdigest(),solver_config=json.loads(json.dumps(asdict(core.sim.config),default=str)),
        graph_source_sha256=sha(__file__),calibrated_runtime_sha256=sha(OUT/'calibrated_runtime.py'))
    if hasattr(core,'dr_bank'):
        identity['static_physical_domains_sha256']=hashlib.sha256(np.ascontiguousarray(core.dr_bank).tobytes()).hexdigest()
        identity['mesh_indices_sha256']=hashlib.sha256(np.ascontiguousarray(getattr(core,'mesh_indices',np.full(core.num_envs,4))).tobytes()).hexdigest()
        identity['M5_domain_adapter_SHA']=sha(OUT/'m5_domain.py') if core.split=='train' else None
    key=hashlib.sha256(json.dumps(identity,sort_keys=True,default=str).encode()).hexdigest()
    return identity,key

def error(a,b):
    q,v=a;bq,bv=b
    return dict(position_m=float(np.max(np.abs(q[:,16:19]-bq[:,16:19]))),joint_rad=float(np.max(np.abs(q[:,:16]-bq[:,:16]))),quaternion_component=float(np.max(np.abs(q[:,19:23]-bq[:,19:23]))),velocity_component=float(np.max(np.abs(v-bv))))

def install(core):
    sim=core.sim;n=core.num_envs;profile='substep_lead' if getattr(core,'substep_lead',False) else 'fixed_command'
    identity,identity_sha=qualification_identity(core,profile)
    dest=OUT/'qualification'/f'M5_graph_{profile}_n{n}_{identity_sha}.json';native=sim.Step_GPU
    if dest.exists() and json.loads(dest.read_text())['status']=='failed':return dict(enabled=False,reason='previous capture/qualification failed; fresh context eager fallback',qualification=str(dest))
    ids=np.arange(n);q0,v0=sim.GetState();u0=sim.GetControl();act0=sim.GetActivation();start=time.monotonic()
    def reset():
        sim.ResetWorlds(ids,q0,v0,u0);sim.SetActivation(act0)
    try:
        # Compile lazily allocated kernels before capture, then reconstruct the
        # same reset state. Evaluations always begin at a declared reset.
        native(16);reset()
        with wp.ScopedCapture(device=sim.device) as cap:native(16)
        graph=cap.graph;reset()
        def replay(steps=1):
            if steps!=16 or sim._has_control_sequence:raise ValueError('M5 graph only ordinary16-substep control')
            wp.capture_launch(graph)
        if dest.exists() and json.loads(dest.read_text())['status']=='pass':
            sim.Step_GPU=replay;return dict(enabled=True,qualification=str(dest),requalified_shape=False)
        rng=np.random.default_rng(2026112119);increments=rng.normal(0,.006,(12,n,16)).astype(np.float32)
        lower=sim.mjm.actuator_ctrlrange[:,0];upper=sim.mjm.actuator_ctrlrange[:,1]
        def trajectory(stepper):
            reset();records=[];beg=time.monotonic();target=u0.copy()
            for delta in increments:
                target=np.clip(target+delta,lower,upper);sim.SetControl(target);stepper(16);records.append(sim.GetState())
            diag=sim.Diagnostics()
            finite=all(np.isfinite(q).all() and np.isfinite(v).all() for q,v in records) and all(np.isfinite(diag[k]).all() for k in ['r_p','r_d','r_c'])
            return records,time.monotonic()-beg,finite,diag
        eager,te,fe,de=trajectory(native);repeat,tr,fr,dr=trajectory(native);captured,tg,fg,dg=trajectory(replay)
        bounds={'position_m':5e-5,'joint_rad':1e-3,'quaternion_component':1e-3,'velocity_component':.05}
        floors={k:0. for k in bounds};differences={k:0. for k in bounds}
        for e,r,g in zip(eager,repeat,captured):
            er=error(e,r);eg=error(e,g)
            for k in bounds:floors[k]=max(floors[k],er[k]);differences[k]=max(differences[k],eg[k])
        thresholds={k:max(bounds[k],5*floors[k]) for k in bounds}
        passed=fe and fr and fg and all(differences[k]<=thresholds[k] for k in bounds)
        np.savez_compressed(dest.with_suffix('.npz'),eager_qpos=np.stack([r[0] for r in eager]),repeat_qpos=np.stack([r[0] for r in repeat]),graph_qpos=np.stack([r[0] for r in captured]),eager_qvel=np.stack([r[1] for r in eager]),repeat_qvel=np.stack([r[1] for r in repeat]),graph_qvel=np.stack([r[1] for r in captured]),increments=increments)
        write(dest,dict(status='pass' if passed else 'failed',UTC=utc(),envs=n,qualification_identity=identity,qualification_identity_sha256=identity_sha,solver_settings_changed=False,substeps=16,qualification_controls=12,all_finite=fe and fr and fg,repeat_floor=floors,graph_difference=differences,thresholds=thresholds,eager_seconds=te,repeat_seconds=tr,graph_seconds=tg,elapsed_seconds=time.monotonic()-start,graph_speed_ratio=te/tg,source_sha256=sha(__file__),claim='bounded short-trajectory execution qualification; no long-trajectory bitwise equivalence claim'))
        reset()
        if passed:sim.Step_GPU=replay
        return dict(enabled=passed,qualification=str(dest),requalified_shape=True)
    except BaseException:
        write(dest,dict(status='failed',UTC=utc(),envs=n,qualification_identity=identity,qualification_identity_sha256=identity_sha,traceback=traceback.format_exc(),next_fresh_process='eager fallback; no solver parameter changes'))
        raise

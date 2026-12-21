"""Apply static PG to Newton's builder before collision/solver construction."""
from workspace import *
from contextlib import contextmanager
import numpy as np,warp as wp,hashlib

def support(core):
    from domain_v1 import bank_for
    n=core.num_envs;seed=core.assignment_seed;rows=np.arange(n)%4096
    b=bank_for('M5','PG' if core.physical_dr else 'C',4096,seed)
    if core.physical_dr:
        b[:,1]=np.repeat(np.random.default_rng(np.random.SeedSequence([20261121,seed,431])).uniform(.1,1.9,2048),2)
    indices=np.random.default_rng(np.random.SeedSequence([20261121,seed,982])).integers(0,9,4096)[rows] if core.physical_dr else np.full(n,4)
    return b[rows],indices

@contextmanager
def builder_domains(core):
    import newton,mujoco
    from newton._src.geometry import compute_shape_radius
    bank,indices=support(core);old=newton.ModelBuilder.replicate
    evidence={}
    def replicate(builder,template,*args,**kwargs):
        answer=old(builder,template,*args,**kwargs)
        assert len(builder.body_label)==core.num_envs*len(template.body_label)
        mj=mujoco.MjModel.from_xml_path(str(core.task.getModelPath()))
        object_local=[i for i,label in enumerate(template.body_label) if label.rsplit('/',1)[-1]=='obj'];assert len(object_local)==1
        nb=len(template.body_label);obj=np.array([i*nb+object_local[0] for i in range(core.num_envs)])
        for w,bid in enumerate(obj):
            scale=float(bank[w,0]);builder.body_mass[bid]*=scale;builder.body_inv_mass[bid]/=scale
            builder.body_inertia[bid]=wp.mat33(*(np.asarray(builder.body_inertia[bid]).reshape(-1)*scale))
            builder.body_inv_inertia[bid]=wp.mat33(*(np.asarray(builder.body_inv_inertia[bid]).reshape(-1)/scale))
        boxes=np.zeros(core.num_envs,int);tips=np.zeros(core.num_envs,int);collision_shapes=[]
        collides=int(newton.ShapeFlags.COLLIDE_SHAPES)
        for sid,label in enumerate(builder.shape_label):
            body=builder.shape_body[sid];w=builder.shape_world[sid]
            if body<0 or not (int(builder.shape_flags[sid])&collides):continue
            assert 0<=w<core.num_envs
            name=label.rsplit('/',1)[-1];gid=mj.geom(name).id;collision_shapes.append(sid)
            builder.shape_material_mu[sid]*=float(bank[w,1])
            factor=1.
            if int(mj.geom_type[gid])==int(mujoco.mjtGeom.mjGEOM_BOX) and name!='obj':
                factor=float(bank[w,2]);boxes[w]+=1
            elif name in ['if_tip','mf_tip','rf_tip','th_tip']:
                factor=float(np.linspace(.95,1.05,9)[indices[w]]);tips[w]+=1
                # The Newton source mesh uses its original origin. Compensate
                # translation to scale about the same compiled body-frame center.
                pose=np.asarray(builder.shape_transform[sid]).copy();center=mj.geom_pos[gid]
                pose[:3]=factor*pose[:3]+(1-factor)*center
                builder.shape_transform[sid]=wp.transform(wp.vec3(*pose[:3]),wp.quat(*pose[3:]))
            if factor!=1.:
                builder.shape_scale[sid]=wp.vec3(*(np.asarray(builder.shape_scale[sid])*factor))
                builder.shape_collision_radius[sid]=compute_shape_radius(builder.shape_type[sid],builder.shape_scale[sid],builder.shape_source[sid])
        assert np.all(boxes==24) and np.all(tips==4)
        evidence.update(object_body_ids=obj,collision_shape_ids=np.asarray(collision_shapes),box_counts=boxes,tip_counts=tips,expected_scale=np.asarray(builder.shape_scale)[collision_shapes].copy(),expected_transform=np.asarray(builder.shape_transform)[collision_shapes].copy(),expected_mu=np.asarray(builder.shape_material_mu)[collision_shapes].copy())
        return answer
    newton.ModelBuilder.replicate=replicate
    try:yield
    finally:newton.ModelBuilder.replicate=old
    core._m5_domain_evidence=evidence

def apply(core,bank,physical):
    expected,indices=support(core);np.testing.assert_array_equal(bank,expected)
    core.dr_bank=bank.copy();core.mesh_indices=indices
    core.dr_details=dict(status='pass',model='M5',arm='PG' if physical else 'nominal',columns=['mass_inertia_scale','sliding_friction_scale','hand_box_scale','unused_nominal_tau','unused_nominal_damping'],canonical_support=4096,static_per_world=True,support_index_rule='world%4096',bank_sha256=hashlib.sha256(bank.tobytes()).hexdigest(),K_randomized=False)
    core.mesh_details=dict(scale_values=np.linspace(.95,1.05,9)[indices].tolist(),same_MJWarp_body_frame_anchor=True,newton_builder_before_finalize=True)
    if not physical:
        core.dr_readback={};return
    e=core._m5_domain_evidence;m=core.sim.model;obj=e['object_body_ids'];ids=e['collision_shape_ids']
    mass=m.body_mass.numpy();inertia=m.body_inertia.numpy();inv=m.body_inv_mass.numpy();invI=m.body_inv_inertia.numpy()
    for field,key in [('shape_scale','expected_scale'),('shape_transform','expected_transform'),('shape_material_mu','expected_mu')]:
        np.testing.assert_allclose(getattr(m,field).numpy()[ids],e[key],rtol=3e-6,atol=2e-8)
    nominal_mass=float(core.sim.mjm.body('obj').mass[0]);nominal_inertia=core.sim.mjm.body('obj').inertia
    np.testing.assert_allclose(mass[obj],nominal_mass*bank[:,0],rtol=3e-6)
    np.testing.assert_allclose(inv[obj],1/(nominal_mass*bank[:,0]),rtol=3e-6)
    np.testing.assert_allclose(inertia[obj],np.eye(3)[None]*nominal_inertia[None,:,None]*bank[:,0,None,None],rtol=3e-6,atol=1e-12)
    core.dr_readback=dict(object_body_ids=obj,object_mass=mass[obj],object_inertia=inertia[obj],object_inv_mass=inv[obj],object_inv_inertia=invI[obj],collision_shape_ids=ids,shape_scale=m.shape_scale.numpy()[ids],shape_transform=m.shape_transform.numpy()[ids],shape_material_mu=m.shape_material_mu.numpy()[ids],shape_collision_aabb_lower=m.shape_collision_aabb_lower.numpy()[ids],shape_collision_aabb_upper=m.shape_collision_aabb_upper.numpy()[ids])
    core.dr_details.update(actual_Newton_model_readback_pass=True,before_collision_and_solver_construction=True,derived_inertial_and_collision_bounds_recomputed=True)

class M5TrainingGuard:
    def __init__(self,core,out):
        from m5_graph import install
        proof=install(core);assert proof['enabled'],'Actual full8192 M5 graph qualification required'
        self.graph=proof;self.core=core;self.sim=core.sim;self.capfirst=wp.full(core.num_envs,-1,dtype=int,device=core.device)
        native_check=core.sim.CheckCapacity
        def checked():
            from guard_v3 import CapacityFault
            try:native_check()
            except RuntimeError as error:
                bad=core.sim._contact_peak.numpy()>=core.sim.contact_capacity
                self.capfirst.assign(np.where(bad,0,-1).astype(np.int32))
                raise CapacityFault(str(error)) from error
        core.sim.CheckCapacity=checked
        write(Path(out)/'M5_training_guard.json',dict(status='pass',graph=proof,numerical_observation='postcontrol q/v/activation and PADMM residuals; original M5 evaluation control-boundary protocol',substep_finite_observation_claim=False,source_sha256=sha(__file__)))

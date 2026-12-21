"""Complete immutable collision mesh assets; world-local compiled geometry IDs.

Non-contact offline asset holders remain in the isolated XML so the compiler
materializes all convex metadata. They have no contact-compatible mask, no body
mass and are outside the scene; their overhead is measured, not hidden.
"""
from workspace import *
import numpy as np

SCALES=np.linspace(.95,1.05,9)
FIELDS=['geom_dataid','geom_pos','geom_quat','geom_size','geom_aabb','geom_rbound']
TIPS={'if_tip':'tip','mf_tip':'tip','rf_tip':'tip','th_tip':'thumb_tip'}
DEST=OUT/'mesh_assets'

def compile_bank(scene=None,dest=None):
    import mujoco
    assert mujoco.__version__=='3.14.0'
    dest=Path(dest or DEST);dest.mkdir(exist_ok=True)
    scene=Path(scene) if scene else BANK/'models/scene_rollout.xml'
    spec=mujoco.MjSpec.from_file(str(scene));spec.compiler.meshdir=str(scene.parent/'leap_hand/assets')
    spec.compiler.texturedir=str(scene.parent/str(spec.compiler.texturedir))
    originals={name:np.array(spec.geom(name).pos).copy() for name in TIPS}
    assets=['tip','thumb_tip']
    for i,s in enumerate(SCALES):
        for name in ['tip','thumb_tip']:
            new=f'dr_{name}_{i}';spec.add_mesh(name=new,file=str(scene.parent/'leap_hand/assets'/f'{name}.obj'),scale=[s]*3);assets.append(new)
    for i,name in enumerate(assets):
        spec.worldbody.add_geom(name=f'dr_noncontact_asset_holder_{i}',type=mujoco.mjtGeom.mjGEOM_MESH,meshname=name,contype=16384,conaffinity=0,density=0.,pos=[100.,100.,100.],group=5)
    base=spec.compile();tipids=np.array([base.geom(n).id for n in TIPS]);holders=np.array([base.geom(f'dr_noncontact_asset_holder_{i}').id for i in range(len(assets))])
    for g in holders:
        assert not np.any((base.geom_contype[g]&base.geom_conaffinity)|(base.geom_conaffinity[g]&base.geom_contype))
    fields={name:[] for name in FIELDS};variants=[]
    shared=['mesh_vert','mesh_vertadr','mesh_vertnum','mesh_face','mesh_graphadr','mesh_graph','mesh_polyadr','mesh_polynum','mesh_polynormal','mesh_polyvertadr','mesh_polyvertnum','mesh_polyvert','mesh_polymapadr','mesh_polymapnum','mesh_polymap']
    for i,s in enumerate(SCALES):
        for name,asset in TIPS.items():spec.geom(name).meshname=f'dr_{asset}_{i}';spec.geom(name).pos=originals[name]
        raw=spec.compile()
        for name,g in zip(TIPS,tipids):spec.geom(name).pos=originals[name]+base.geom_pos[g]-raw.geom_pos[g]
        model=spec.compile()
        for field in shared:np.testing.assert_array_equal(getattr(model,field),getattr(base,field),err_msg=field)
        for field in ['body_mass','body_inertia','body_ipos','body_iquat','jnt_pos','jnt_axis','actuator_ctrlrange']:
            np.testing.assert_array_equal(getattr(model,field),getattr(base,field))
        for field in FIELDS:fields[field].append(getattr(model,field).copy())
        variants.append(dict(scale=float(s),tip_mesh_ids=model.geom_dataid[tipids].tolist(),tip_centers=model.geom_pos[tipids].tolist(),span_x_mm=float(np.ptp(model.mesh_vert[model.mesh_vertadr[model.geom_dataid[tipids[0]]]:model.mesh_vertadr[model.geom_dataid[tipids[0]]]+model.mesh_vertnum[model.geom_dataid[tipids[0]]]],axis=0)[0]*1000)))
        if i==4:(dest/'complete_nominal.xml').write_text(spec.to_xml())
    np.savez_compressed(dest/'variants.npz',scales=SCALES,tip_ids=tipids,holder_ids=holders,**{k:np.stack(v) for k,v in fields.items()})
    check=mujoco.MjModel.from_xml_path(str(dest/'complete_nominal.xml'))
    for field in FIELDS:np.testing.assert_allclose(getattr(check,field),fields[field][4],rtol=1e-6,atol=1e-9)
    write(dest/'manifest.json',dict(status='complete_cpu_asset_bank',UTC=utc(),scale_support=SCALES.tolist(),nominal_xml=str(dest/'complete_nominal.xml'),xml_sha256=sha(dest/'complete_nominal.xml'),variants_sha256=sha(dest/'variants.npz'),source_scene=str(scene),source_sha256=sha(scene),shared_convex_metadata_exact=True,anchor='nominal mesh volume centroid; engineering assumption, not hardware measurement',hand_inertials_fixed=True,holders=dict(count=len(holders),collision_pairs_allowed=0,world_position=[100,100,100],visual_group=5),variants=variants))

def apply(core,indices):
    import warp as wp
    from dr_adapter_v1 import expand
    dest=getattr(core,'mesh_asset_dir',DEST)
    if not (dest/'manifest.json').exists():compile_bank(core.task.getModelPath(),dest)
    with np.load(dest/'variants.npz',allow_pickle=False) as z:
        tips=z['tip_ids'];n=core.num_envs;indices=np.asarray(indices,int);assert indices.shape==(n,)
        expand(core.sim.m,n,set(FIELDS))
        for field in FIELDS:
            arr=getattr(core.sim.m,field);v=arr.numpy()
            if arr.ndim==1:
                assert core.config.rollout_model=='M3' and field=='geom_dataid'
                assert np.all(indices==indices[0]),'Shared mesh-ID layout requires a homogeneous mesh subpool'
                v[tips]=z[field][indices[0],tips]
            else:v[:,tips]=z[field][indices][:,tips].reshape(v[:,tips].shape)
            arr.assign(v)
        readback={}
        for field in FIELDS:
            arr=getattr(core.sim.m,field);v=arr.numpy()
            actual=np.broadcast_to(v[tips],(n,len(tips))).copy() if arr.ndim==1 else v[:,tips].copy()
            readback[field]=actual
            np.testing.assert_allclose(actual,z[field][indices][:,tips].reshape(actual.shape),rtol=1e-6,atol=1e-8)
    wp.synchronize_device(core.sim.config.device)
    core.mesh_indices=indices.copy();core.mesh_readback=readback
    return dict(indices=indices.tolist(),scale_values=SCALES[indices].tolist(),shared_four_tips=True,static_per_world=True,actual_geometry_fields_readback_pass=True,anchor='nominal collision-mesh volume centroid',asset_manifest=str(dest/'manifest.json'))

if __name__=='__main__':
    compile_bank();print(json.dumps(dict(status='pass',manifest=str(DEST/'manifest.json'))))

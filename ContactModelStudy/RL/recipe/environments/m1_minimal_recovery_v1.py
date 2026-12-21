"""Clear only undefined derived force entries in worlds already being reset.

No q/v/activation/control, finite force entry, peer world, model parameter,
native stepping operation, solver setting or random draw is changed.
"""
import numpy as np
import warp as wp

@wp.kernel
def clear_invalid_reset_force(ids:wp.array(dtype=wp.int32),force:wp.array2d(dtype=wp.float32),count:wp.array(dtype=wp.int32)):
    row,j=wp.tid();w=ids[row]
    if not wp.isfinite(force[w,j]):
        force[w,j]=0.0
        wp.atomic_add(count,0,1)

def install(sim,records,verify=True):
    assert not getattr(sim,'_m1_minimal_recovery_installed',False)
    assert type(sim).__name__=='VectorizedMujoco'
    original=sim.ResetWorlds
    def reset(ids,q,v=None,u=None):
        original(ids,q,v,u)
        ids=np.asarray(ids,dtype=np.int32)
        if not len(ids):return
        before=sim.d.qfrc_constraint.numpy()
        expected=before.copy();rows=expected[ids].copy();invalid=~np.isfinite(rows)
        rows[invalid]=0;expected[ids]=rows
        state_before=None
        if verify:state_before=[a.copy() for a in [*sim.GetState(),sim.GetControl(),sim.GetActivation()]]
        count=wp.zeros(1,dtype=wp.int32,device=sim.config.device)
        wp.launch(clear_invalid_reset_force,dim=(len(ids),before.shape[1]),
                  inputs=[wp.array(ids,dtype=wp.int32,device=sim.config.device),sim.d.qfrc_constraint,count],device=sim.config.device)
        changed=int(count.numpy()[0]);assert changed==int(invalid.sum())
        after=sim.d.qfrc_constraint.numpy()
        np.testing.assert_array_equal(after,expected)
        if verify:
            for a,b in zip(state_before,[*sim.GetState(),sim.GetControl(),sim.GetActivation()]):np.testing.assert_array_equal(a,b)
        records.append({'reset_world_count':len(ids),'cleared_nonfinite_force_entries':changed,
                        'finite_entries_and_all_peer_force_bytes_preserved':True,'q_v_control_activation_preserved':True,
                        'physics_or_DR_parameters_changed':False})
    sim.ResetWorlds=reset;sim._m1_minimal_recovery_installed=True

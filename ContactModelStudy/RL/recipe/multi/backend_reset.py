"""M1's minimal undefined-force reset, qualified for the other native layouts."""
import numpy as np,warp as wp
from m1_minimal_recovery_v1 import clear_invalid_reset_force

def install(sim,records):
    assert not getattr(sim,'_mixed_minimal_reset_installed',False)
    original=sim.ResetWorlds
    def reset(ids,q,v=None,u=None):
        original(ids,q,v,u);ids=np.asarray(ids,np.int32)
        if not len(ids):return
        before=sim.d.qfrc_constraint.numpy();expected=before.copy()
        selected=expected[ids].copy();bad=~np.isfinite(selected);selected[bad]=0;expected[ids]=selected
        state_before=[a.copy() for a in (*sim.GetState(),sim.GetControl(),sim.GetActivation())]
        count=wp.zeros(1,dtype=wp.int32,device=sim.config.device)
        wp.launch(clear_invalid_reset_force,dim=(len(ids),before.shape[1]),
            inputs=[wp.array(ids,dtype=wp.int32,device=sim.config.device),sim.d.qfrc_constraint,count],device=sim.config.device)
        changed=int(count.numpy()[0]);assert changed==int(bad.sum())
        np.testing.assert_array_equal(sim.d.qfrc_constraint.numpy(),expected)
        for a,b in zip(state_before,(*sim.GetState(),sim.GetControl(),sim.GetActivation())):np.testing.assert_array_equal(a,b)
        if changed:records.append(dict(reset_worlds=ids.tolist(),cleared_nonfinite_force_entries=changed,
            finite_force_entries_and_all_peers_preserved=True,q_v_control_activation_preserved=True,
            native_solver_or_domain_parameters_changed=False))
    sim.ResetWorlds=reset;sim._mixed_minimal_reset_installed=True

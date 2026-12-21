"""Observation-only crash ring; never modifies actions, physics, rewards or PPO."""
from collections import deque
import json
from pathlib import Path
import traceback
from hold_env import HoldEnv


class EvidenceHoldEnv(HoldEnv):
    def __init__(self,core,output):
        super().__init__(core,output)
        self.pre_control_ring=deque(maxlen=8)
        self.evidence_control_count=0

    def step(self,actions):
        # The native finite-state checker still owns acceptance. Copies stay on
        # the device; only a failure triggers CPU serialization, with no masking.
        q,v=self.env._state()
        self.evidence_control_count+=1
        self.pre_control_ring.append(dict(control_index=self.evidence_control_count,
            qpos=q.detach().clone(),qvel=v.detach().clone(),
            target=self.env._target.detach().clone(),raw_action=actions.detach().clone(),
            clock=self.env._steps.detach().clone(),goals=self.env._goals.detach().clone(),
            bank_rows=self.env.bank_rows.copy()))
        try:
            return super().step(actions)
        except BaseException:
            error=traceback.format_exc()
            try:
                import numpy as np
                records=list(self.pre_control_ring)
                data={key:np.stack([r[key] if key=='bank_rows' else r[key].detach().cpu().numpy() for r in records])
                    for key in ['qpos','qvel','target','raw_action','clock','goals','bank_rows']}
                data['control_index']=np.asarray([r['control_index'] for r in records])
                data['emitted_control_at_failure']=self.env.sim.GetControl()
                data['failed_qpos'],data['failed_qvel']=self.env.sim.GetState()
                np.savez_compressed(self.output/'failure_pre_control_ring.npz',**data)
                (self.output/'failure_evidence_QA.json').write_text(json.dumps(dict(status='saved',
                    original_error=error,records=len(records),control_index=self.evidence_control_count,
                    pre_qvu_rawactions_saved=True,pre_states_all_finite=bool(np.isfinite(data['qpos']).all() and np.isfinite(data['qvel']).all()),
                    original_actions_unchanged=True,zero_extra_physics=True,
                    first_bad_physics_substep_proved=False,exact_hidden_state_replay_claim=False),indent=2)+'\n')
            except BaseException:
                (self.output/'failure_evidence_save_error.json').write_text(json.dumps(dict(original_error=error,
                    evidence_save_error=traceback.format_exc(),science_failure_not_replaced=True),indent=2)+'\n')
            raise

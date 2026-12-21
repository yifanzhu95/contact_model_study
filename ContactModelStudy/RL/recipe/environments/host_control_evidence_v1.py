"""Persist pre-control host copies; never change simulator, actions, resets or RNG."""
from pathlib import Path
import hashlib, json, random, traceback
import numpy as np
import torch
from failure_evidence_v1 import EvidenceHoldEnv as OriginalEvidenceHoldEnv

def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()

class HostEvidenceHoldEnv(OriginalEvidenceHoldEnv):
    def __init__(self, core, output):
        super().__init__(core, output)
        self.host_count = 0
        self.host_output = Path(output)/'host_control_evidence'
        self.host_output.mkdir(exist_ok=False)
        self.host_sparse = {k:getattr(core.sim.m,k).numpy().copy()
                            for k in ['M_mulm_rowadr','M_mulm_col','M_mulm_madr']}
        np.savez(self.host_output/'initial_sparse_mass_indices.npz', **self.host_sparse)
        self.host_record = dict(protocol='read_only_precontrol_rolling8_v1',
            observer_source=str(Path(__file__).resolve()), observer_sha256=sha(__file__),
            original_environment_source_sha256=sha(__import__('failure_evidence_v1').__file__),
            snapshots_precede_original_step=True, new_physics_steps=0,
            new_policy_inferences=0, new_PPO_updates=0,
            runtime_synchronization_and_IO_added=True, root_cause_fix_claimed=False)
        self._host_write('manifest.json', self.host_record)

    def _host_write(self, name, value):
        target=self.host_output/name
        temp=target.with_suffix(target.suffix+'.tmp')
        temp.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n')
        temp.replace(target)

    def _host_capture(self, actions):
        core=self.env; self.host_count+=1; k=self.host_count
        first_rng = None
        if k == 1:
            first_rng=(torch.get_rng_state().clone(), torch.cuda.get_rng_state().clone(),
                       np.random.get_state(), random.getstate())
        q,v=core.sim.GetState(); u=core.sim.GetControl()
        values=dict(control=np.asarray(k), qpos=q, qvel=v, control_target=u,
                    raw_actions=actions.detach().cpu().numpy(), episode_steps=core._steps.detach().cpu().numpy())
        for field in ['qacc','qacc_warmstart','qfrc_constraint','nefc','solver_niter']:
            values[field]=getattr(core.sim.d,field).numpy()
        slot=self.host_output/f'host_precontrol_slot{(k-1)%8:02d}.npz'
        temp=slot.with_suffix('.tmp.npz')
        np.savez(temp,**values);temp.replace(slot)
        if k == 1 or k % 32 == 0:
            for field, initial in self.host_sparse.items():
                np.testing.assert_array_equal(getattr(core.sim.m,field).numpy(),initial)
        if first_rng is not None:
            a,b,c,d=first_rng
            assert torch.equal(a,torch.get_rng_state()) and torch.equal(b,torch.cuda.get_rng_state())
            now=np.random.get_state()
            assert c[0]==now[0] and np.array_equal(c[1],now[1]) and c[2:]==now[2:]
            assert d==random.getstate()
            self.host_record['first_capture_all_learning_RNG_exact_unchanged']=True
            self._host_write('manifest.json',self.host_record)
        self._host_write('latest.json',dict(control=k,path=str(slot),sha256=sha(slot),
                         sparse_indices_unchanged_at_latest_check=True))

    def step(self, actions):
        try:
            self._host_capture(actions)
            return super().step(actions)
        except BaseException:
            # These files are already on the host and need no poisoned-context reads.
            self._host_write('failure.json',dict(control=self.host_count,traceback=traceback.format_exc(),
                CPU_snapshot_sha256={str(p):sha(p) for p in self.host_output.glob('host_precontrol_slot*.npz')},
                original_failure_not_replaced=True, new_physics_steps=0,new_policy_inferences=0,new_PPO_updates=0))
            raise

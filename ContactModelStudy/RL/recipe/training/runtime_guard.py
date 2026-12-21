"""Sticky finite-envelope checks at all 17 physics boundaries; no reward clipping."""
from pathlib import Path
from dataclasses import asdict
import numpy as np
import torch
import warp as wp
from workspace import write, append, utc, sha
from recipe_env import RecipeGuard
from guard_v3 import LocalNumericalFault, CapacityFault
from runtime_policy import Envelope, REASONS, classify_first_onsets


@wp.kernel
def check_envelope(q: wp.array2d(dtype=wp.float32), v: wp.array2d(dtype=wp.float32),
                   goals: wp.array2d(dtype=wp.float32), first: wp.array(dtype=int),
                   flags: wp.array(dtype=int), envelope_first: wp.array(dtype=int),
                   envelope_flags: wp.array(dtype=int), dmax: float, vmax: float,
                   wmax: float, qerror: float, k: int):
    w = wp.tid()
    d2 = float(0.0)
    v2 = float(0.0)
    w2 = float(0.0)
    q2 = float(0.0)
    for j in range(3):
        dd = q[w, 16+j] - goals[w, j]
        d2 += dd * dd
        vv = v[w, 16+j]
        v2 += vv * vv
        ww = v[w, 19+j]
        w2 += ww * ww
    for j in range(4):
        qq = q[w, 19+j]
        q2 += qq * qq
    bits = int(0)
    if d2 > dmax*dmax:
        bits = bits | 32
    if v2 > vmax*vmax:
        bits = bits | 64
    if w2 > wmax*wmax:
        bits = bits | 128
    if wp.abs(wp.sqrt(q2) - 1.0) > qerror:
        bits = bits | 256
    if bits != 0:
        envelope_flags[w] = envelope_flags[w] | bits
        if envelope_first[w] < 0:
            envelope_first[w] = k
        if first[w] < 0:
            first[w] = k
            flags[w] = flags[w] | bits


@wp.kernel
def record_boundary(q: wp.array2d(dtype=wp.float32), v: wp.array2d(dtype=wp.float32),
                    a: wp.array2d(dtype=wp.float32), f: wp.array2d(dtype=wp.float32),
                    act: wp.array2d(dtype=wp.float32), ctrl: wp.array2d(dtype=wp.float32),
                    tape: wp.array3d(dtype=wp.float32), k: int):
    w, j = wp.tid()
    if j < 23:
        tape[k, w, j] = q[w, j]
    elif j < 45:
        tape[k, w, j] = v[w, j-23]
    elif j < 67:
        tape[k, w, j] = a[w, j-45]
    elif j < 89:
        tape[k, w, j] = f[w, j-67]
    elif j < 105:
        tape[k, w, j] = act[w, j-89]
    else:
        tape[k, w, j] = ctrl[w, j-105]


class RuntimeGuard(RecipeGuard):
    def __init__(self, core, out):
        assert core.config.rollout_model in ('M1','M2','M3','M4','M6')
        self.limits = Envelope()
        n, device = core.num_envs, core.sim.config.device
        self.envelope_first = wp.empty(n, dtype=int, device=device)
        self.envelope_flags = wp.zeros(n, dtype=int, device=device)
        self.tape = wp.empty((17, n, 121), dtype=wp.float32, device=device)
        self.goals = wp.from_torch(core._goals.contiguous())
        self.context = None
        self.latest_event = None
        super().__init__(core, out)
        core.runtime_guard = self
        write(Path(out) / 'runtime_envelope_contract.json', dict(
            limits=asdict(self.limits), reasons=REASONS, status='engineering_exclusion_rule',
            simulator_artifact_proven=False, ordinary_drop_is_not_an_exclusion_rule=True,
            physics_dt=.004, checks_per_control=17, reward_clipping=False,
            source_sha256=sha(__file__), native_GPU_qualification='pending'))

    def body(self):
        self.envelope_first.fill_(-1)
        self.envelope_flags.zero_()
        return super().body()

    def observe(self, k):
        super().observe(k)
        l = self.limits
        wp.launch(check_envelope, dim=self.core.num_envs,
                  inputs=[self.d.qpos, self.d.qvel, self.goals, self.first, self.flags,
                          self.envelope_first, self.envelope_flags, l.distance_m,
                          l.linear_speed_m_s, l.angular_speed_rad_s, l.quaternion_norm_error, k],
                  device=self.sim.config.device)
        wp.launch(record_boundary, dim=(self.core.num_envs, 121),
                  inputs=[self.d.qpos, self.d.qvel, self.d.qacc, self.d.qfrc_constraint,
                          self.d.act, self.d.ctrl, self.tape, k], device=self.sim.config.device)

    def set_context(self, **context):
        self.context = context
        self.latest_event = None

    def _seal(self, bad, cap):
        if self.context is None:
            raise RuntimeError('Missing pre-action evidence context')
        worlds = np.union1d(bad, cap).astype(np.int64)
        ids = torch.as_tensor(worlds, device=self.core.device)

        def selected(x):
            if torch.is_tensor(x):
                return x[ids].detach().cpu().clone()
            if isinstance(x, np.ndarray) and len(x) == self.core.num_envs:
                return x[worlds].copy()
            if isinstance(x, dict):
                return {k: selected(v) for k, v in x.items()}
            return x

        payload = dict(worlds=worlds, context={k: selected(v) for k, v in self.context.items()
                                             if k != 'rng_before_action'},
                       rng_before_action=self.context['rng_before_action'],
                       tape=wp.to_torch(self.tape).index_select(1, ids).detach().cpu().clone(),
                       first_bad_substep=self.first.numpy()[worlds],
                       envelope_first=self.envelope_first.numpy()[worlds],
                       envelope_bits=self.envelope_flags.numpy()[worlds],
                       nonfinite_or_envelope_bits=self.flags.numpy()[worlds],
                       capacity_worlds=cap, capacity_peaks=self.peaks.numpy(),
                       static_physical_domains=self.core.dr_bank[worlds].copy(),
                       physical_hidden_state_saved=False, independent_artifact_proof=False)
        folder=self.out / 'runtime_events' / f'control{self.control:09d}'
        folder.mkdir(parents=True, exist_ok=False)
        p=folder / 'evidence.pt'
        with p.open('xb') as f:
            torch.save(payload, f)
        finite_envelope,nonfinite=classify_first_onsets(payload['tape'].numpy(),
                             payload['first_bad_substep'],payload['envelope_first'])
        record=dict(UTC=utc(), control_index=self.control, worlds=worlds.tolist(),
                    finite_envelope_worlds=worlds[finite_envelope].tolist(),
                    nonfinite_physics_worlds=worlds[nonfinite].tolist(),
                    capacity_worlds=cap.tolist(), evidence=str(p), evidence_sha256=sha(p),
                    update_pending=self.context['update_pending'],
                    current_transition_accepted_for_PPO=False,
                    final_update_disposition='pending; check committed ledger',
                    artifact_proven=False)
        write(folder/'summary.json', record)
        append(self.out/'runtime_events.jsonl', record)
        self.latest_event=record

    def step(self, steps=1):
        # Parent preserves the native 16 substeps and records solver warnings.
        try:
            return super().step(steps)
        except (LocalNumericalFault, CapacityFault):
            bad=np.flatnonzero(self.first.numpy() >= 0)
            cap=np.flatnonzero(self.capfirst.numpy() >= 0)
            self._seal(bad, cap)
            raise


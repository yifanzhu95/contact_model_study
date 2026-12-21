"""Versioned M5-origin reset and fixed-goal500 task; native dynamics/PPO unchanged."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from scipy.spatial.transform import Rotation
from ContactModelStudy.RL.TrainEnv import TrainEnv

PROFILE = "m5_eval_reset_fixed500_goal8_nominal_v2"
BOUNDS = dict(joint_rad=1e-5, position_m=1e-6, orientation_rad=1e-5,
              velocity_component=1e-5, control_rad=1e-6)


def readback(actual_q, actual_v, actual_u, q, v, u):
    """Units distinguish quaternion sign/roundoff from actual rotation error."""
    a, b = Rotation.from_quat(actual_q[:, [20,21,22,19]]), Rotation.from_quat(q[:, [20,21,22,19]])
    errors = dict(joint_rad=float(abs(actual_q[:,:16]-q[:,:16]).max()),
                  position_m=float(abs(actual_q[:,16:19]-q[:,16:19]).max()),
                  orientation_rad=float((a.inv()*b).magnitude().max()),
                  velocity_component=float(abs(actual_v-v).max()),
                  control_rad=float(abs(actual_u-u).max()))
    if not all(np.isfinite(x).all() for x in (actual_q, actual_v, actual_u)):
        raise FloatingPointError("Nonfinite actual reset state/control")
    if any(errors[k] > BOUNDS[k] for k in errors):
        raise RuntimeError("Reset readback outside frozen engineering bounds: "+json.dumps(errors))
    return errors


class EpisodeEvents:
    """CPU-testable episode bookkeeping, independent of physical success formula."""
    def __init__(self, n):
        self.ever = np.zeros(n, bool)
        self.first = np.full(n, -1, np.int64)

    def observe(self, success, drop, step):
        success = np.asarray(success, bool) & ~np.asarray(drop, bool)
        new = success & ~self.ever
        self.first[new] = np.asarray(step)[new]
        self.ever |= success
        return success

    def reset(self, ids):
        self.ever[ids] = False
        self.first[ids] = -1


class MpcAlignedEnv(TrainEnv):
    allowed_models = ("M1", "M2")
    scene_role = "rollout"

    def __init__(self, config, bank_path, *, split="train", event_path=None,
                 assignment_seed=None):
        if (config.rollout_model not in self.allowed_models or config.goal_difficulty != 8
                or config.episode_steps != 500 or config.settle_s != 0
                or (config.hand_acc, config.obj_acc) != ("high", "high")):
            raise ValueError("Explicit high/high goal8 fixed500 direct-reset contract required")
        self.bank_path = Path(bank_path)
        meta = json.loads(self.bank_path.with_suffix(".json").read_text())
        if meta["split"] != split or meta["source_model"] != "M5" or meta["geometry"] != "full_eval":
            raise ValueError("Wrong bank provenance/split")
        self.bank_sha = hashlib.sha256(self.bank_path.read_bytes()).hexdigest()
        if self.bank_sha != meta["sha256"]:
            raise ValueError("Bank hash mismatch")
        with np.load(self.bank_path) as z:
            self.bank_q, self.bank_v, self.bank_u = (z[k].copy() for k in ("qpos", "qvel", "control"))
        if self.bank_q.shape != (len(self.bank_u),23) or self.bank_v.shape != (len(self.bank_u),22):
            raise ValueError("Bank dimensions")
        self.split = split
        self.assignment_seed = config.seed if assignment_seed is None else int(assignment_seed)
        self.episode_index = np.full(config.num_envs, -1, np.int64)
        self.bank_rows = np.zeros(config.num_envs, np.int64)
        self.events = EpisodeEvents(config.num_envs)
        self.event_path = Path(event_path) if event_path else None
        self.episode_file = self.event_path.open("x", buffering=1) if self.event_path else None
        self.episodes_completed = 0
        self.last_reset_evidence = None
        super().__init__(config, task_role=self.scene_role)

    def _settle(self, q0, v0, u0):
        # Constructor must not advance Mi. Each episode chooses a source row below.
        return self.bank_q.copy(), self.bank_v.copy()

    def _resetWorlds(self, ids):
        ids = np.asarray(ids, dtype=np.int64)
        self.episode_index[ids] += 1
        rows, goals = [], []
        saved_rng = self.task._rng
        split_code = {"train":1,"validation":2,"test":3}[self.split]
        try:
            for w in ids:
                key = [20261101, split_code, self.assignment_seed, int(w), int(self.episode_index[w])]
                rng = np.random.default_rng(np.random.SeedSequence(key))
                rows.append(int(rng.integers(len(self.bank_q))))
                self.task._rng = rng
                goals.append(self.task.goalRow(self.task.sampleNewGoal(current_goal=self._goal_start)))
        finally:
            self.task._rng = saved_rng
        rows = np.asarray(rows)
        q, v, u = self.bank_q[rows], self.bank_v[rows], self.bank_u[rows]
        self.sim.ResetWorlds(ids, q, v, u)
        aq, av = self.sim.GetState()
        au = self.sim.GetControl()
        errors = readback(aq[ids], av[ids], au[ids], q, v, u)
        self.last_reset_evidence = dict(ids=ids.copy(), rows=rows.copy(), requested_q=q.copy(),
                                       requested_v=v.copy(), requested_u=u.copy(),
                                       actual_q=aq[ids].copy(), actual_v=av[ids].copy(), actual_u=au[ids].copy(), errors=errors)
        self.bank_rows[ids] = rows
        idx = torch.as_tensor(ids, device=self.device)
        self._goals[idx] = torch.as_tensor(np.asarray(goals), dtype=torch.float32, device=self.device)
        self._target[idx] = torch.as_tensor(u, dtype=torch.float32, device=self.device)
        self._steps[idx] = 0
        self.events.reset(ids)
        torch.cuda.synchronize(self.device)

    def _successForTermination(self, instantaneous, dropped):
        # Save evidence before TrainEnv automatically resets completed rows.
        s, d, t = (x.detach().cpu().numpy().copy() for x in (instantaneous, dropped, self._steps))
        self.last_success = self.events.observe(s, d, t)
        self.last_ever, self.last_first = self.events.ever.copy(), self.events.first.copy()
        self.last_episode_index, self.last_bank_rows = self.episode_index.copy(), self.bank_rows.copy()
        return torch.zeros_like(instantaneous)

    def step(self, actions):
        obs, reward, terminated, truncated, info = super().step(actions)
        if "finished" in info:
            f = info["finished"]
            ids = f["ids"].cpu().numpy()
            qs, vs, gs, ts, fs, ds = (f[k].cpu().numpy() for k in ("qpos", "qvel", "goals", "steps", "failure", "deadline"))
            for j, w in enumerate(ids):
                steps = int(ts[j])
                quat_error = float(np.clip(1-float(np.dot(qs[j,19:23],gs[j,3:7]))**2,0,1))
                record = dict(world=int(w), episode=int(self.last_episode_index[w]),
                    bank_row=int(self.last_bank_rows[w]), bank_sha256=self.bank_sha,
                    ever_success=bool(self.last_ever[w]),
                    first_success_step=int(self.last_first[w]) if self.last_first[w]>=0 else None,
                    first_success_seconds=float(self.last_first[w]*self.config.control_dt) if self.last_first[w]>=0 else None,
                    final_success=bool(self.last_success[w]), drop=bool(fs[j]),
                    deadline=bool(ds[j]), actual_length=steps,
                    goal=gs[j].tolist(), other_failure=None,
                    final_position_error_m=float(np.linalg.norm(qs[j,16:19]-gs[j,:3])),
                    final_orientation_error_1dot2=quat_error,
                    final_object_mixed_velocity_norm=float(np.linalg.norm(vs[j,16:22])))
                if self.episode_file:
                    self.episode_file.write(json.dumps(record, allow_nan=False)+"\n")
                self.episodes_completed += 1
            f["ever_success"] = torch.as_tensor(self.last_ever[ids],device=self.device)
            f["first_success_step"] = torch.as_tensor(self.last_first[ids],device=self.device)
            f["final_success"] = torch.as_tensor(self.last_success[ids],device=self.device)
        return obs, reward, terminated, truncated, info

    def administrative_snapshot(self, path, reason):
        """All unfinished rows remain visible; do not count them as completed episodes."""
        q,v = self.sim.GetState()
        np.savez_compressed(path, qpos=q, qvel=v, control=self.sim.GetControl(),
            goal=self._goals.cpu().numpy(), steps=self._steps.cpu().numpy(),
            world=np.arange(self.num_envs), episode=self.episode_index, bank_row=self.bank_rows,
            ever_success=self.events.ever, first_success_step=self.events.first,
            administrative_reason=np.array(reason))

    def describe(self):
        return {**super().describe(), "task_variant":PROFILE, "bank_sha256":self.bank_sha,
            "bank_path":str(self.bank_path), "split":self.split,
            "assignment_seed":self.assignment_seed,"success_termination":False,
            "fixed_goal_until_drop_or_500":True,"additional_Mi_settling":False,
            "hidden_state_equivalence_claimed":False}

    def close(self):
        if self.episode_file:
            self.episode_file.close()
            self.episode_file = None
        super().close()


class MpcAlignedEvalEnv(MpcAlignedEnv):
    """Same observation/action/reset contract; only common evaluator role differs."""
    allowed_models = ("M5",)
    scene_role = "eval"

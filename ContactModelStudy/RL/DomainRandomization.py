"""M2 static per-world mass/inertia and common sliding-friction randomization.

Parameters are sampled once before settling. Nothing rewrites model constants
while other episodes are alive. Native MJWarp recomputes its derived constants;
each world resets to its own settled grasp, with the existing task/physics.
"""
from __future__ import annotations

from dataclasses import fields
import hashlib
import numpy as np
import warp as wp

from ContactModelStudy.RL.TrainEnv import TrainEnv

PROFILE = "m2_static_mass_friction_v1"


def parameter_bank(n, spec):
    if spec.get("profile") != PROFILE:
        raise ValueError(f"Expected domain profile {PROFILE}")
    rng = np.random.default_rng(spec["seed"])
    columns = []
    for key in ("mass_inertia_scale", "sliding_friction_scale"):
        low, high = spec[key]
        if not np.isfinite([low, high]).all() or not 0 < low <= high:
            raise ValueError(f"Invalid positive domain interval {key}")
        columns.append(rng.uniform(low, high, size=n))
    return np.column_stack(columns).astype(np.float32)


def _expand_batched(owner, n):
    """Materialize native '*' arrays with real world strides before set_const.

    Upload defaults have broadcast stride zero. Native constant recomputation
    writes several output fields, so expanding inputs alone would cause races.
    This pinned model needs only ~15 MiB for all 1024-world model arrays.
    """
    for f in fields(owner):
        if isinstance(f.type, wp.array) and f.type.shape[0] == "*":
            value = getattr(owner, f.name)
            assert value.shape[0] == 1
            data = np.repeat(value.numpy(), n, axis=0)
            setattr(owner, f.name, wp.array(data, dtype=value.dtype,
                                          shape=(n, *value.shape[1:]), device=value.device))


def apply_static_domains(sim, bank):
    """Call only at construction, before any ongoing episode or CUDA capture."""
    from comfree_warp.mujoco_warp._src.io import set_const

    bank = np.asarray(bank, np.float32)
    if bank.shape != (sim.N, 2) or not np.isfinite(bank).all() or (bank <= 0).any():
        raise ValueError("Domain bank must be positive finite (num_envs, 2)")
    host, model = sim.mjm, sim.m
    obj = host.body("obj").id
    _expand_batched(model, sim.N)
    _expand_batched(model.stat, sim.N)
    mass = model.body_mass.numpy()
    inertia = model.body_inertia.numpy()
    mass[:, obj] *= bank[:, 0]
    inertia[:, obj] *= bank[:, 0, None]
    model.body_mass.assign(mass)
    model.body_inertia.assign(inertia)
    collision_ids = np.flatnonzero((host.geom_contype != 0) | (host.geom_conaffinity != 0))
    friction = model.geom_friction.numpy()
    friction[:, collision_ids, 0] *= bank[:, 1, None]
    model.geom_friction.assign(friction)
    if host.npair:
        pair = model.pair_friction.numpy()
        pair[:, :, :2] *= bank[:, 1, None, None]
        model.pair_friction.assign(pair)
    # This temporarily evaluates qpos0 and is safe here: no episode has begun.
    set_const(model, sim.d)
    wp.synchronize_device(sim.config.device)
    return {"object_body_id": int(obj), "nominal_object_mass_kg": float(host.body_mass[obj]),
            "nominal_object_inertia_kg_m2": host.body_inertia[obj].tolist(),
            "collision_geom_ids": collision_ids.tolist(),
            "nominal_sliding_friction": host.geom_friction[collision_ids, 0].tolist(),
            "constant_update": "pinned native MJWarp set_const, all '*' model/stat fields materialized before any episode"}


class DomainTrainEnv(TrainEnv):
    def __init__(self, config, domain, *, goal_provider=None, bank=None, task_role="rollout"):
        if config.rollout_model != "M2" or config.task_name != "cube_reorient":
            raise ValueError("DR1 qualification covers only M2 cube reorientation")
        self.domain_spec = dict(domain)
        sampled = parameter_bank(config.num_envs, domain)
        self.domain_bank = (sampled if bank is None else
                            np.asarray(bank, dtype=np.float32).copy())
        for column, key in enumerate(("mass_inertia_scale", "sliding_friction_scale")):
            low, high = domain[key]
            if self.domain_bank.shape != (config.num_envs, 2) or not np.isfinite(self.domain_bank).all():
                raise ValueError("Domain bank must be finite (num_envs, 2)")
            if (self.domain_bank[:,column] < low-1e-6).any() or (self.domain_bank[:,column] > high+1e-6).any():
                raise ValueError(f"Domain bank outside declared interval: {key}")
        super().__init__(config, goal_provider=goal_provider, task_role=task_role)

    def _settle(self, q0, v0, u0):
        self.domain_details = apply_static_domains(self.sim, self.domain_bank)
        self.sim.ResetWorlds(np.arange(self.num_envs), np.tile(q0, (self.num_envs, 1)),
                             np.tile(v0, (self.num_envs, 1)), np.tile(u0, (self.num_envs, 1)))
        if self.config.settle_steps:
            self.sim.Step(self.config.settle_steps)
        self.sim.CheckCapacity()
        q, v = self.sim.GetState()
        failed = self.task.isFailure(self.sim).numpy()
        if not np.isfinite(q).all() or not np.isfinite(v).all() or failed.any():
            raise RuntimeError(f"Domain-bank settling failed; preserve all parameter rows: {np.flatnonzero(failed).tolist()}")
        return q.copy(), v.copy()

    def _startStates(self, ids):
        return self.start_q[ids].copy(), self.start_v[ids].copy()

    def describe(self):
        return {**super().describe(), "domain_randomization": self.domain_spec,
                "domain_sampling": "static independent parameters per world at construction; reset keeps that world's domain/start",
                "domain_bank_sha256": hashlib.sha256(self.domain_bank.tobytes()).hexdigest()}

    def domain_manifest(self):
        return {"config": self.domain_spec, "details": self.domain_details,
                "columns": ["mass_inertia_scale", "sliding_friction_scale"],
                "bank": self.domain_bank.tolist(),
                "start_qpos": self.start_q.tolist(), "start_qvel": self.start_v.tolist(),
                "contract": self.describe()}


def make_domain_env(config, domain, **kwargs):
    from ContactModelStudy.RL.KaminoDomains import PROFILE as KAMINO, KaminoDomainTrainEnv
    if domain.get("profile") == KAMINO:
        return KaminoDomainTrainEnv(config, domain, **kwargs)
    """Dispatch explicit versioned profiles without changing historical DR1."""
    from ContactModelStudy.RL.NestedDomains import PROFILE as NESTED, NestedDomainTrainEnv
    if domain.get("profile") == NESTED:
        return NestedDomainTrainEnv(config, domain, **kwargs)
    return DomainTrainEnv(config, domain, **kwargs)

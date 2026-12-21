"""Static physical, collision-box, and effective-contact domain banks.

Collision approximation changes leave visual meshes, body inertia and topology
fixed. Box size, broadphase AABB and sphere radius change together. No model
array is rewritten during a live episode. Ranges are engineering assumptions.
"""
from __future__ import annotations

import hashlib
import numpy as np
import warp as wp

from ContactModelStudy.RL.TrainEnv import TrainEnv
from ContactModelStudy.RL.DomainRandomization import apply_static_domains

PROFILE = "static_nested_collision_dr_v1"
COLUMNS = ("mass_inertia_scale", "sliding_friction_scale", "hand_collision_box_scale",
           "contact_parameter_1_scale", "contact_parameter_2_scale")


def parameter_bank(n, spec):
    if spec.get("profile") != PROFILE:
        raise ValueError(f"Expected domain profile {PROFILE}")
    rng = np.random.default_rng(spec["seed"])
    columns = []
    for key in COLUMNS:
        low, high = spec[key]
        if not np.isfinite([low, high]).all() or not 0 < low <= high:
            raise ValueError(f"Invalid positive interval {key}")
        columns.append(rng.uniform(low, high, n))
    return np.column_stack(columns).astype(np.float32)


def apply_nested_domains(sim, bank, contact_model):
    import mujoco

    bank = np.asarray(bank, dtype=np.float32)
    if bank.shape != (sim.N, len(COLUMNS)) or not np.isfinite(bank).all() or (bank <= 0).any():
        raise ValueError("Nested domain bank must be positive finite (num_envs, 5)")
    if contact_model not in ("M1", "M2", "M3", "M4"):
        raise ValueError("Nested profile currently supports M1/M2/M3/M4; no backend substitution")
    # This expands all native '*' fields and recomputes mass/inertia constants.
    details = apply_static_domains(sim, bank[:, :2])
    host, model = sim.mjm, sim.m
    obj = host.body("obj").id
    collision = (host.geom_contype != 0) | (host.geom_conaffinity != 0)
    ids = np.flatnonzero(collision & (host.geom_bodyid != 0) & (host.geom_bodyid != obj)
                         & (host.geom_type == int(mujoco.mjtGeom.mjGEOM_BOX)))
    if not len(ids):
        raise ValueError("No collidable hand boxes; this shape profile is inapplicable")
    sizes = model.geom_size.numpy()
    aabb = model.geom_aabb.numpy()
    radius = model.geom_rbound.numpy()
    sizes[:, ids] *= bank[:, 2, None, None]
    # Native AABB stores geom-local center and half-size, not body coordinates.
    aabb[:, ids, 1] *= bank[:, 2, None, None]
    radius[:, ids] *= bank[:, 2, None]
    model.geom_size.assign(sizes)
    model.geom_aabb.assign(aabb)
    model.geom_rbound.assign(radius)
    collision_ids = np.flatnonzero(collision)
    if contact_model in ("M1", "M2"):
        reference = model.geom_solref.numpy()
        if (reference[:, collision_ids] <= 0).any():
            raise ValueError("Positive solref time-constant/damping form required")
        reference[:, collision_ids, 0] *= bank[:, 3, None]
        reference[:, collision_ids, 0] = np.maximum(reference[:, collision_ids, 0],
                                                    2 * sim.config.timestep)
        reference[:, collision_ids, 1] *= bank[:, 4, None]
        model.geom_solref.assign(reference)
        if host.npair:
            pair = model.pair_solref.numpy()
            if (pair <= 0).any():
                raise ValueError("Positive pair solref required")
            pair[:, :, 0] = np.maximum(pair[:, :, 0] * bank[:, 3, None], 2 * sim.config.timestep)
            pair[:, :, 1] *= bank[:, 4, None]
            model.pair_solref.assign(pair)
        parameters = ["MuJoCo positive solref timeconst (s)", "MuJoCo solref damping ratio"]
    elif contact_model == "M3":
        # These fields are added by comfree_warp.api, outside the base dataclass.
        # Its native contact solver indexes a world-sized array directly.
        model.comfree_stiffness = wp.array(sim.config.stiffness * bank[:, 3],
                                          dtype=wp.float32, device=sim.config.device)
        model.comfree_damping = wp.array(sim.config.damping * bank[:, 4],
                                        dtype=wp.float32, device=sim.config.device)
        parameters = ["ComFree dimensionless stiffness", "ComFree dimensionless damping"]
    else:
        # XPBD reads its own contact-row controls, not MuJoCo solref. These are
        # numerical contact-response parameters, not calibrated material values.
        sim.xpbd_relaxation = wp.array(sim.config.relaxation * bank[:, 3],
                                       dtype=wp.float32, device=sim.config.device)
        sim.xpbd_vmax_depenetration = wp.array(sim.config.vmax_depenetration * bank[:, 4],
                                              dtype=wp.float32, device=sim.config.device)
        parameters = ["XPBD contact-row relaxation (dimensionless)",
                      "XPBD penetration correction / row velocity cap (m/s)"]
    wp.synchronize_device(sim.config.device)
    return {**details, "hand_collision_box_ids": ids.tolist(),
            "hand_collision_box_names": [host.geom(int(i)).name for i in ids],
            "nominal_hand_collision_box_sizes": host.geom_size[ids].tolist(),
            "contact_model": contact_model, "contact_parameter_columns": parameters,
            "shape_scope": "shared isotropic scale per world on collidable hand boxes only; "
                           "geom centers/topology, visual meshes, cube, body mass/inertia unchanged by shape scale",
            "shape_constants": "geom_size, geom_aabb half-size and geom_rbound scaled consistently"}


class NestedDomainTrainEnv(TrainEnv):
    def __init__(self, config, domain, *, goal_provider=None, bank=None, task_role="rollout", canonical_states=None):
        if config.rollout_model not in ("M1", "M2", "M3", "M4") or config.task_name != "cube_reorient":
            raise ValueError("Nested profile currently supports M1/M2/M3/M4 cube reorientation only")
        self.domain_spec = dict(domain)
        self.canonical_states = canonical_states
        sampled = parameter_bank(config.num_envs, domain)
        self.domain_bank = sampled if bank is None else np.asarray(bank, np.float32).copy()
        if self.domain_bank.shape != sampled.shape or not np.isfinite(self.domain_bank).all():
            raise ValueError("Invalid nested domain bank shape or nonfinite parameter")
        for j, key in enumerate(COLUMNS):
            low, high = domain[key]
            if (self.domain_bank[:, j] < low - 1e-6).any() or (self.domain_bank[:, j] > high + 1e-6).any():
                raise ValueError(f"Domain bank outside declared interval: {key}")
        super().__init__(config, goal_provider=goal_provider, task_role=task_role)

    def _settle(self, q0, v0, u0):
        self.domain_details = apply_nested_domains(self.sim, self.domain_bank, self.config.rollout_model)
        if self.canonical_states is not None:
            q, v = (np.asarray(x).copy() for x in self.canonical_states)
            if q.shape != (self.num_envs, len(q0)) or v.shape != (self.num_envs, len(v0)) or not np.isfinite(q).all() or not np.isfinite(v).all():
                raise ValueError("Canonical generalized state bank has invalid dimensions or values")
            self.sim.ResetWorlds(np.arange(self.num_envs), q, v, np.tile(u0, (self.num_envs, 1)))
            self.sim.CheckCapacity()
            actual_q, actual_v = self.sim.GetState()
            np.testing.assert_allclose(actual_q, q, rtol=0, atol=1e-7)
            np.testing.assert_allclose(actual_v, v, rtol=0, atol=1e-7)
            return q, v
        self.sim.ResetWorlds(np.arange(self.num_envs), np.tile(q0, (self.num_envs, 1)),
                             np.tile(v0, (self.num_envs, 1)), np.tile(u0, (self.num_envs, 1)))
        if self.config.settle_steps:
            self.sim.Step(self.config.settle_steps)
        self.sim.CheckCapacity()
        q, v = self.sim.GetState()
        failed = self.task.isFailure(self.sim).numpy()
        if not np.isfinite(q).all() or not np.isfinite(v).all() or failed.any():
            raise RuntimeError(f"Nested-bank settling failed; preserve all rows: {np.flatnonzero(failed).tolist()}")
        return q.copy(), v.copy()

    def _startStates(self, ids):
        return self.start_q[ids].copy(), self.start_v[ids].copy()

    def describe(self):
        return {**super().describe(), "domain_randomization": self.domain_spec,
                "domain_sampling": "static per-world bank at construction; each reset retains its own domain/start",
                "initial_state_source": "explicit canonical qpos/qvel without additional settling" if self.canonical_states is not None else "independent native settling",
                "domain_bank_sha256": hashlib.sha256(self.domain_bank.tobytes()).hexdigest()}

    def domain_manifest(self):
        return {"config": self.domain_spec, "details": self.domain_details,
                "columns": list(COLUMNS), "bank": self.domain_bank.tolist(),
                "start_qpos": self.start_q.tolist(), "start_qvel": self.start_v.tolist(),
                "contract": self.describe()}

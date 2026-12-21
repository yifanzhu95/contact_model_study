"""Static M5 physical/hand-box domains, installed before native solver creation.

The last two shared bank columns must be identity: hard NCP has no matching
physical soft-contact stiffness/damping here. Numerical solver controls stay
fixed. No dynamic per-episode changes or material-table mutation are used.
"""
from __future__ import annotations

import hashlib
import numpy as np

from ContactModelStudy.RL.TrainEnv import TrainEnv

PROFILE = "kamino_static_mass_friction_box_v1"
COLUMNS = ("mass_inertia_scale", "sliding_friction_scale", "hand_collision_box_scale",
           "contact_parameter_1_scale", "contact_parameter_2_scale")


def apply_kamino_domains(sim, bank):
    """Called exactly once between Newton model finalize and SolverKamino init."""
    import newton

    bank = np.asarray(bank, np.float32)
    if bank.shape != (sim.N, 5) or not np.isfinite(bank).all() or (bank <= 0).any():
        raise ValueError("M5 static bank must be positive finite (N,5)")
    if not np.array_equal(bank[:, 3:], np.ones((sim.N, 2), np.float32)):
        raise ValueError("M5 has no qualified corresponding physical contact parameters; preserve unsupported cases")
    m = sim.model
    bw, sw = m.body_world.numpy(), m.shape_world.numpy()
    labels = [str(x).rsplit('/', 1)[-1] for x in m.body_label]
    obj = np.array([i for i, name in enumerate(labels) if name == 'obj'], dtype=int)
    if len(obj) != sim.N or sorted(bw[obj]) != list(range(sim.N)):
        raise ValueError("Expected one uniquely mapped object body per native world")
    obj = obj[np.argsort(bw[obj])]
    mass, inertia = m.body_mass.numpy(), m.body_inertia.numpy()
    inv_mass, inv_inertia = m.body_inv_mass.numpy(), m.body_inv_inertia.numpy()
    nominal_mass, nominal_inertia = mass[obj].copy(), inertia[obj].copy()
    mass[obj] *= bank[:, 0]
    inertia[obj] *= bank[:, 0, None, None]
    inv_mass[obj] /= bank[:, 0]
    inv_inertia[obj] /= bank[:, 0, None, None]
    for field, values in ((m.body_mass, mass), (m.body_inertia, inertia),
                          (m.body_inv_mass, inv_mass), (m.body_inv_inertia, inv_inertia)):
        field.assign(values)
    collides = (m.shape_flags.numpy() & int(newton.ShapeFlags.COLLIDE_SHAPES)) != 0
    if (sw[collides] < 0).any():
        raise ValueError("Global colliders need an explicit physical-domain rule")
    friction = m.shape_material_mu.numpy()
    nominal_mu = friction.copy()
    friction[collides] *= bank[sw[collides], 1]
    m.shape_material_mu.assign(friction)
    # Replication retains identical labels. Kamino registers a new material
    # for each distinct (mu,restitution), using a shape label as its name.
    # Give replicated shapes unique provenance before material registration.
    m.shape_label = [f'domain_world{int(w)}/{label}' for w, label in zip(sw, m.shape_label)]
    owner = m.shape_body.numpy()
    hand_boxes = np.flatnonzero(collides & (owner >= 0) & ~np.isin(owner, obj)
                               & (m.shape_type.numpy() == int(newton.GeoType.BOX)))
    if not len(hand_boxes):
        raise ValueError("M5 scene has no collidable hand boxes")
    sizes = m.shape_scale.numpy()
    nominal_sizes = sizes[hand_boxes].copy()
    sizes[hand_boxes] *= bank[sw[hand_boxes], 2, None]
    m.shape_scale.assign(sizes)
    # These native arrays are aliased into ModelKamino. The detector caches
    # converted scale/radius at construction and rebuilds world AABBs each step.
    radius = m.shape_collision_radius.numpy()
    radius[hand_boxes] = np.linalg.norm(sizes[hand_boxes], axis=1)
    m.shape_collision_radius.assign(radius)
    for field, sign in ((m.shape_collision_aabb_lower, -1), (m.shape_collision_aabb_upper, 1)):
        values = field.numpy()
        values[hand_boxes] = sign * sizes[hand_boxes]
        field.assign(values)
    return dict(object_body_ids=obj.tolist(), collision_shape_ids=np.flatnonzero(collides).tolist(),
                hand_collision_box_ids=hand_boxes.tolist(),
                hand_collision_box_names=[m.shape_label[i] for i in hand_boxes],
                nominal_object_mass_kg=nominal_mass.tolist(), nominal_object_inertia=nominal_inertia.tolist(),
                nominal_sliding_friction=nominal_mu[collides].tolist(),
                nominal_hand_collision_box_sizes=nominal_sizes.tolist(),
                initialization='before SolverKamino construction; native mass/inverse mass/inertia/inverse inertia; '
                               'per-shape mu deduplicated into native materials; box scale/radius/local AABB cached consistently',
                contact_parameters='identity only; no qualified physical stiffness/damping counterpart',
                shape_scope='collidable hand boxes only; centers/topology/visual meshes/cube/inertia unchanged by size factor')


def verify_kamino_domains(sim):
    """Check solver-consumed arrays after native solver/cache construction."""
    m, k = sim.model, sim.solver._model_kamino
    ids = np.array(sim.static_domain_details['hand_collision_box_ids'])
    detector = sim.solver._collision_detector_kamino._unified_pipeline
    np.testing.assert_allclose(k.bodies.inv_m_i.numpy(), m.body_inv_mass.numpy(), rtol=1e-6, atol=0)
    np.testing.assert_allclose(k.bodies.inv_i_I_i.numpy(), m.body_inv_inertia.numpy(), rtol=1e-6, atol=0)
    np.testing.assert_array_equal(k.geoms.params.numpy(), m.shape_scale.numpy())
    np.testing.assert_allclose(detector.geom_data.numpy()[ids, :3], m.shape_scale.numpy()[ids], rtol=1e-6, atol=0)
    np.testing.assert_allclose(detector.collision_radius.numpy()[ids],
                               np.linalg.norm(m.shape_scale.numpy()[ids], axis=1), rtol=1e-6, atol=0)
    materials = k.geoms.material.numpy()
    live = materials >= 0
    expected = m.shape_material_mu.numpy()[live]
    for field in (k.materials.static_friction, k.materials.dynamic_friction):
        np.testing.assert_allclose(field.numpy()[materials[live]], expected, rtol=1e-6, atol=0)
    return dict(native_inertia_material_scale_radius_readback=True,
                native_material_count=int(k.materials.num_materials),
                hand_boxes_per_world=np.bincount(m.shape_world.numpy()[ids], minlength=sim.N).tolist())


class KaminoDomainTrainEnv(TrainEnv):
    def __init__(self, config, domain, *, goal_provider=None, bank=None, task_role='rollout', canonical_states=None):
        if domain.get('profile') != PROFILE or config.rollout_model != 'M5' or config.task_name != 'cube_reorient':
            raise ValueError('Expected explicitly versioned M5 cube physical/box profile')
        self.domain_spec, self.canonical_states = dict(domain), canonical_states
        rng = np.random.default_rng(domain['seed'])
        sampled = []
        for key in COLUMNS:
            low, high = domain[key]
            if not np.isfinite([low, high]).all() or not 0 < low <= high:
                raise ValueError(f'Invalid interval {key}')
            sampled.append(rng.uniform(low, high, config.num_envs))
        self.domain_bank = np.column_stack(sampled).astype(np.float32) if bank is None else np.asarray(bank, np.float32).copy()
        if self.domain_bank.shape != (config.num_envs, 5) or not np.isfinite(self.domain_bank).all():
            raise ValueError('Invalid M5 bank dimensions/values')
        for j, key in enumerate(COLUMNS):
            low, high = domain[key]
            if (self.domain_bank[:, j] < low - 1e-6).any() or (self.domain_bank[:, j] > high + 1e-6).any():
                raise ValueError(f'M5 bank outside interval: {key}')
        if not np.all(self.domain_bank[:, 3:] == 1):
            raise ValueError('M5 contact-parameter bank unsupported; no silent no-op')
        super().__init__(config, goal_provider=goal_provider, task_role=task_role)

    def _makeSimulator(self):
        from ContactModelStudy.Simulators.Kamino import Kamino, KaminoConfig
        def transform(sim):
            sim.static_domain_details = apply_kamino_domains(sim, self.domain_bank)
        sim = Kamino(self.task.getModelPath(), KaminoConfig(timestep=self.config.physics_dt,
                     device=str(self.device)), N=self.num_envs, model_transform=transform)
        self.domain_details = {**sim.static_domain_details, **verify_kamino_domains(sim)}
        return sim

    def _settle(self, q0, v0, u0):
        if self.canonical_states is None:
            q, v = np.tile(q0, (self.num_envs, 1)), np.tile(v0, (self.num_envs, 1))
        else:
            q, v = (np.asarray(x).copy() for x in self.canonical_states)
        if q.shape != (self.num_envs, len(q0)) or v.shape != (self.num_envs, len(v0)) or not np.isfinite(q).all() or not np.isfinite(v).all():
            raise ValueError('Invalid M5 start-state bank')
        self.sim.ResetWorlds(np.arange(self.num_envs), q, v, np.tile(u0, (self.num_envs, 1)))
        if self.canonical_states is None and self.config.settle_steps:
            self.sim.Step(self.config.settle_steps)
        self.sim.CheckCapacity()
        actual_q, actual_v = self.sim.GetState()
        if self.canonical_states is not None:
            np.testing.assert_allclose(actual_q, q, rtol=0, atol=1e-7)
            np.testing.assert_allclose(actual_v, v, rtol=0, atol=1e-7)
        else:
            failed = self.task.isFailure(self.sim).numpy()
            if not np.isfinite(actual_q).all() or not np.isfinite(actual_v).all() or failed.any():
                raise RuntimeError(f'M5 native-bank settling failed; preserve all rows: {np.flatnonzero(failed).tolist()}')
        return actual_q.copy(), actual_v.copy()

    def _startStates(self, ids):
        return self.start_q[ids].copy(), self.start_v[ids].copy()

    def describe(self):
        return {**super().describe(), 'domain_randomization': self.domain_spec,
                'domain_sampling': 'static per-world at construction; reset retains own domain/start',
                'initial_state_source': 'canonical qpos/qvel, no settling; hidden states not matched' if self.canonical_states is not None else 'independent native settling',
                'domain_bank_sha256': hashlib.sha256(self.domain_bank.tobytes()).hexdigest()}

    def domain_manifest(self):
        return dict(config=self.domain_spec, details=self.domain_details, columns=list(COLUMNS),
                    bank=self.domain_bank.tolist(), start_qpos=self.start_q.tolist(),
                    start_qvel=self.start_v.tolist(), contract=self.describe())

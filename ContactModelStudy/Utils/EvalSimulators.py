"""Building the evaluation simulator by name.

The eval simulator is the high-fidelity "real" world an episode is scored in.
Every choice runs the eval MJCF at the timestep given. Two kinds:

* **CPU simulators** (``EVAL_SIMS``): ``mujoco``, ``pinocchio``, ``drake``, each
  with its default solver settings. Drake cannot load the LEAP scenes: their
  hand carries joint frictionloss (since 2026-12-21), which Drake does not model.
* **GPU contact models** (``EVAL_PRESETS``): ``M1``-``M6``, exactly the rollout
  contact model of that name (``ContactModelPresets``), built with one world and
  wrapped in ``SingleWorld`` so it reads like a CPU simulator. Planning with one
  model and judging in another gives the rollout x eval matrix. The preset is
  resolved at the *eval* timestep, so M1's time constant, ``2 * dt``, is twice
  the eval step here, and with the eval task's own tuning for the model
  (``TaskBase.CONTACT_PARAMS``), as on the rollout side. M5 (Kamino) needs Newton
  (the ``kamino`` extra) and M6 the private ``comfree_warp`` 0.3.

Pinocchio, Drake and the GPU backends are imported only when chosen, so a
machine with only MuJoCo installed can still use the rest.
"""

from __future__ import annotations

from ContactModelStudy.Simulators.Simulator import Simulator


def _mujoco():
    from ContactModelStudy.Simulators.Mujoco import Mujoco, MujocoConfig
    return Mujoco, MujocoConfig


def _pinocchio():
    from ContactModelStudy.Simulators.Pinocchio import Pinocchio, PinocchioConfig
    return Pinocchio, PinocchioConfig


def _drake():
    from ContactModelStudy.Simulators.Drake import Drake, DrakeConfig
    return Drake, DrakeConfig


#: CPU eval simulators by name: each gives ``(simulator class, config class)``.
EVAL_SIMS = {"mujoco": _mujoco, "pinocchio": _pinocchio, "drake": _drake}

#: GPU contact models usable as the eval simulator, by preset name.
EVAL_PRESETS = ("M1", "M2", "M3", "M4", "M5", "M6")

#: Config fields set on a GPU eval preset on top of the preset itself, by model.
#: The per-world contact and constraint buffers already cover the eval scenes.
#: M5: PADMM's 200-iteration cap leaves a few hard thumb-contact steps
#: unconverged, and on the calibrated hand (2026-12-21) about 2% of held states
#: then spike a thumb joint to 30 rad/s to 1e6 rad/s within 96 ms, flinging the object.
#: Every spike was on such a step; with a 1000 cap none spiked (3072 recorded
#: states, all three objects), and a step still averages ~60 iterations.
#: Only the eval sim gets it: M5 as a rollout model keeps its preset.
EVAL_PRESET_OVERRIDES: dict[str, dict] = {"M5": {"padmm_max_iterations": 1000}}


def evalSimNames() -> list[str]:
    """Every name ``makeEvalSim`` accepts."""
    return sorted(EVAL_SIMS) + list(EVAL_PRESETS)


def isGpuEvalSim(name: str) -> bool:
    """Whether the named eval simulator runs on the GPU (and so needs one)."""
    return name in EVAL_PRESETS


def _check(name: str) -> None:
    if name not in EVAL_SIMS and name not in EVAL_PRESETS:
        raise ValueError(f"unknown eval simulator {name!r}; choose from {evalSimNames()}")


def evalSimConfig(name: str, timestep: float, task=None):
    """``(class name, config)`` of the named eval simulator, without building it.

    What ``makeEvalSim`` would build, for describing a run in a process that
    does not hold the simulator itself.
    """
    _check(name)
    if isGpuEvalSim(name):
        from ContactModelStudy.Utils.ContactModelPresets import getContactModel
        model = getContactModel(name)
        return model.simulatorClass.__name__, model.makeConfig(task, timestep=timestep,
                                                               **EVAL_PRESET_OVERRIDES.get(name, {}))
    sim_cls, cfg_cls = EVAL_SIMS[name]()
    return sim_cls.__name__, cfg_cls(timestep=timestep)


def makeEvalSim(name: str, xml: str, timestep: float, task=None) -> Simulator:
    """Build the named eval simulator on ``xml``.

    Args:
        name: A CPU simulator (``"mujoco"``, ``"pinocchio"``, ``"drake"``) or a
            GPU contact model (``"M1"``-``"M6"``).
        xml: Path to the eval MJCF.
        timestep: Physics timestep in seconds.
        task: The eval task. A GPU contact model gets its tuning for that
            model (``TaskBase.contactParams``); a CPU simulator ignores it.

    Returns:
        A ``Simulator``. A GPU model comes wrapped in ``SingleWorld``.

    Raises:
        ValueError: If ``name`` is not a known simulator.
    """
    _check(name)
    if isGpuEvalSim(name):
        from ContactModelStudy.Simulators.SingleWorld import SingleWorld
        from ContactModelStudy.Utils.ContactModelPresets import GetContactModelSim
        return SingleWorld(GetContactModelSim(name, xml, N=1, task=task, timestep=timestep,
                                              **EVAL_PRESET_OVERRIDES.get(name, {})))
    sim_cls, cfg_cls = EVAL_SIMS[name]()
    return sim_cls(xml, cfg_cls(timestep=timestep))

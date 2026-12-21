"""Pinned native RSL PPO; additions only observe completed updates and save metadata.

ObservedPPO.update delegates all optimization, returns, clipping, and normalization
to RSL. The hook supplies accounting, finite checks and a clean stop boundary.
"""
from __future__ import annotations

import copy
from importlib.metadata import version
import math
from pathlib import Path

import torch
from rsl_rl.algorithms import PPO
from rsl_rl.runners import OnPolicyRunner

RSL_VERSION = "5.5.1"
POLICY_FORMAT = "leap_rsl_jit_v1"


class TrainingStopped(Exception):
    pass


class ObservedPPO(PPO):
    completed_updates = 0
    after_update = None

    def update(self):
        metrics = super().update()
        self.completed_updates += 1
        if not all(math.isfinite(float(v)) for v in metrics.values()):
            raise FloatingPointError("Nonfinite native PPO loss")
        for model in (self.actor, self.critic):
            if not all(torch.isfinite(p).all().item() for p in model.parameters()):
                raise FloatingPointError("Nonfinite native PPO parameters")
        if self.after_update is not None:
            reason = self.after_update(self, metrics)
            if reason:
                raise TrainingStopped(reason)
        return metrics


class NativeRunner(OnPolicyRunner):
    def __init__(self, env, config, directory, device, *, after_update=None, metadata=None):
        if version("rsl-rl-lib") != RSL_VERSION:
            raise RuntimeError(f"Expected rsl-rl-lib=={RSL_VERSION}")
        config = copy.deepcopy(config)
        config["algorithm"]["class_name"] = "ContactModelStudy.RL.RslAgent:ObservedPPO"
        self.metadata = metadata or {}
        super().__init__(env, config, log_dir=str(directory), device=str(device))
        self.alg.completed_updates = 0
        self.alg.after_update = after_update

    def save(self, path, infos=None):
        infos = dict(self.metadata if infos is None else infos)
        infos["completed_updates"] = self.alg.completed_updates
        infos["resume_mode"] = "new_episodes_after_completed_update"
        infos["torch_rng"] = torch.get_rng_state()
        if str(self.device).startswith("cuda"):
            infos["cuda_rng"] = torch.cuda.get_rng_state(self.device)
        if hasattr(self.env.env.task, "_rng"):
            infos["goal_rng"] = self.env.env.task._rng.bit_generator.state
        super().save(str(path), infos)

    def restore(self, path, *, allow_domain_change=False):
        infos = self.load(str(path), map_location=str(self.device))
        for key in ("environment", "runner_config", "task_variant"):
            if infos.get(key) != self.metadata.get(key):
                raise ValueError(f"Checkpoint {key} differs from this run")
        for key in ("domain_randomization", "continuation_seed"):
            if not allow_domain_change and infos.get(key) != self.metadata.get(key):
                raise ValueError(f"Checkpoint {key} differs; use explicit initialization for a new condition")
        self.alg.completed_updates = int(infos["completed_updates"])
        # Native iter is a zero-based last-iteration index, not a completed count.
        self.current_learning_iteration = self.alg.completed_updates
        torch.set_rng_state(infos["torch_rng"].cpu())
        if "cuda_rng" in infos:
            torch.cuda.set_rng_state(infos["cuda_rng"].cpu(), self.device)
        if "goal_rng" in infos:
            self.env.env.task._rng.bit_generator.state = infos["goal_rng"]
            self.env.env.reset()
        return infos

    def export_actor(self, path, environment):
        """Store scripted raw-observation->latent-mean, including frozen normalization."""
        import json
        model = self.alg.get_policy().as_jit().cpu().eval()
        path = Path(path)
        torch.jit.save(torch.jit.script(model), str(path),
                       _extra_files={"contract.json": json.dumps({"format": POLICY_FORMAT,
                                      "rsl_version": RSL_VERSION, "environment": environment})})


def load_rsl_actor(path):
    import json
    extra = {"contract.json": ""}
    actor = torch.jit.load(str(path), map_location="cpu", _extra_files=extra)
    contract = json.loads(extra["contract.json"])
    if contract.get("format") != POLICY_FORMAT:
        raise ValueError("Unrecognized RSL actor contract")
    actor.eval()
    return actor, contract["environment"]

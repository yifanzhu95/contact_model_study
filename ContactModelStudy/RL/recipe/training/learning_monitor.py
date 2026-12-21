"""Progress and checkpoint bookkeeping around the unchanged official runner.

No PPO override, no repeated learn() fragments, no mode-switching inference call.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import time

import torch
from rsl_rl.runners import OnPolicyRunner
from campaign_io import atomic_json


class LearningRunner(OnPolicyRunner):
    """Only add completed-update records and metadata to native save calls."""

    def __init__(self, env, cfg, log_dir, device, *, output, metadata):
        self.output = Path(output)
        self.metadata = metadata
        self.completed_updates = 0
        self.started = time.monotonic()
        super().__init__(env, cfg, log_dir, device)
        self.native_log = self.logger.log
        self.logger.log = self.record_update

    def record_update(self, **information):
        if time.monotonic() - self.started > self.metadata.get("max_training_seconds", float("inf")):
            raise TimeoutError("Internal training wall limit reached; preserve the previous verified checkpoint")
        completed = int(information["it"]) + 1
        if completed != self.completed_updates + 1:
            raise RuntimeError("Nonsequential completed-update accounting")
        losses = {key: float(value) for key, value in information["loss_dict"].items()}
        if not all(math.isfinite(value) for value in losses.values()):
            raise FloatingPointError("Nonfinite official PPO loss")
        models = (self.alg.actor, self.alg.critic)
        modes = [model.training for model in models] + [model.obs_normalizer.training for model in models]
        expected = completed * self.env.num_envs * self.cfg["num_steps_per_env"]
        counts = [float(model.obs_normalizer.count) for model in models]
        if not all(modes) or counts != [float(expected)] * 2:
            raise RuntimeError("Training modes or normalization counts differ from completed dose")
        if completed == 1 or completed % 50 == 0:
            for model in models:
                if not all(torch.isfinite(t).all() for t in model.state_dict().values()):
                    raise FloatingPointError("Nonfinite model state")
        self.completed_updates = completed
        core = self.env.env
        progress = dict(completed_updates=completed, environment_transitions=expected,
                        vector_steps=self.env.vector_steps, all_training_modes=modes,
                        normalizer_counts=counts, losses=losses,
                        learning_rate=float(information["learning_rate"]),
                        elapsed_seconds=time.monotonic() - self.started,
                        completed_episodes=self.env.completed_episodes,
                        outcomes=self.env.outcomes,
                        action_diagnostics=core.codec.diagnostics() if hasattr(core, "codec") and
                                           hasattr(core.codec, "diagnostics") else None)
        with (self.output / "updates.jsonl").open("a") as stream:
            stream.write(json.dumps(progress, allow_nan=False) + "\n")
        atomic_json(self.output / "progress.json", progress)
        self.native_log(**information)

    def save(self, path, infos=None):
        import random
        import numpy as np
        extra = dict(self.metadata if infos is None else infos)
        extra.update(completed_updates=self.completed_updates,
                     physical_hidden_state_continuity_claimed=False,
                     torch_rng=torch.get_rng_state(), python_rng=random.getstate())
        state = np.random.get_state()
        extra["numpy_rng"] = dict(kind=state[0], keys=state[1].tolist(),
                                  position=int(state[2]), has_gauss=int(state[3]), cached_gaussian=float(state[4]))
        if str(self.device).startswith("cuda"):
            extra["cuda_rng"] = torch.cuda.get_rng_state(self.device)
        super().save(str(path), extra)
        atomic_json(self.output / "latest_checkpoint.json",
                    dict(path=str(Path(path).resolve()), completed_updates=self.completed_updates,
                         native_zero_based_iteration=int(self.current_learning_iteration),
                         exact_physics_resume_claim=False))

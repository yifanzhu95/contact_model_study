"""Official RSL VecEnv protocol over the unchanged fixed-goal native M2 task."""

from __future__ import annotations

import copy
from pathlib import Path

import torch
from rsl_rl.env import VecEnv
from tensordict import TensorDict


class M2VecEnv(VecEnv):
    """Adapt shapes and check lifecycle; delegate all task and physics operations."""

    def __init__(self, core):
        self.env = core
        self.num_envs = core.num_envs
        self.num_actions = core.task.mjm.nu
        self.device = core.device
        self.max_episode_length = core.config.episode_steps
        self.cfg = core.config.to_dict()
        if self.num_actions != 16 or self.max_episode_length != 500:
            raise ValueError("Expected the original 16-action fixed500 task")
        self.vector_steps = 0
        self.completed_episodes = 0
        self.outcomes = {"drops": 0, "deadlines": 0}
        # OnPolicyRunner queries observations without resetting the environment.
        core.reset()

    @property
    def episode_length_buf(self):
        return self.env._steps

    @episode_length_buf.setter
    def episode_length_buf(self, value):
        if not torch.equal(value, self.env._steps):
            raise ValueError("Randomizing episode ages would change the fixed500 contract")

    def _observations(self, raw):
        if raw.shape != (self.num_envs, 73) or not torch.isfinite(raw).all():
            raise ValueError("Expected finite original 73-value observations")
        return TensorDict({"policy": raw}, batch_size=[self.num_envs])

    def get_observations(self):
        return self._observations(self.env.observe())

    def step(self, actions):
        if actions.shape != (self.num_envs, 16) or not torch.isfinite(actions).all():
            raise ValueError("Expected finite (num_envs, 16) latent actions")
        # Do not clip or rescale: the original ActionCodec owns tanh and limits.
        previous_goal = self.env._goals.clone()
        previous_steps = self.env._steps.clone()
        raw, rewards, terminated, truncated, extras = self.env.step(actions)
        if truncated.any() or "time_outs" in extras:
            raise ValueError("The original finite deadline is a terminal, not a timeout bootstrap")
        rewards = rewards.reshape(self.num_envs)
        dones = terminated.reshape(self.num_envs).bool()
        if not torch.isfinite(rewards).all():
            raise FloatingPointError("Nonfinite rewards")
        active = ~dones
        if not torch.equal(self.env._goals[active], previous_goal[active]):
            raise ValueError("A goal changed inside a live fixed-goal episode")
        if not torch.equal(self.env._steps[active], previous_steps[active] + 1):
            raise ValueError("A live episode did not advance exactly one control step")
        if dones.any() and not torch.equal(self.env._steps[dones], torch.zeros_like(self.env._steps[dones])):
            raise ValueError("Ended worlds were not reset to step zero")
        self.vector_steps += 1
        self.completed_episodes += int(dones.sum())
        for key in self.outcomes:
            self.outcomes[key] += int(extras["episode"][key])
        return self._observations(raw), rewards, dones.long(), extras

    def close(self):
        self.env.close()


def state_digest(model) -> str:
    import hashlib
    value = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        value.update(name.encode())
        value.update(str(tensor.dtype).encode())
        value.update(str(tuple(tensor.shape)).encode())
        value.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return value.hexdigest()


def live_training_state(runner) -> dict:
    actor, critic = runner.alg.actor, runner.alg.critic
    return {
        "modes": [actor.training, critic.training,
                  actor.obs_normalizer.training, critic.obs_normalizer.training],
        "normalizer_counts": [float(actor.obs_normalizer.count),
                              float(critic.obs_normalizer.count)],
        "actor": state_digest(actor),
        "critic": state_digest(critic),
    }


def export_without_mode_change(runner, path: Path, metadata: dict) -> dict:
    """Export a copied policy. Never call get_inference_policy on the live runner."""
    import json
    before = live_training_state(runner)
    exported = runner.alg.get_policy().as_jit().cpu().eval()
    torch.jit.save(torch.jit.script(exported), str(path),
                   _extra_files={"contract.json": json.dumps(metadata)})
    after = live_training_state(runner)
    if before != after:
        raise RuntimeError("Export changed the live training state")
    return {"before": before, "after": after, "unchanged": True}


def runner_config(lock: dict) -> dict:
    cfg = copy.deepcopy(lock["contract"]["runner_config"])
    if cfg["algorithm"]["class_name"] != "PPO":
        raise ValueError("Use the official PPO without an algorithm subclass")
    return cfg

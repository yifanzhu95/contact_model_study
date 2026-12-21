"""RSL's tensor contract over the shared task/simulator environment.

No physics, reward, goal sampler, or termination is reimplemented here.
The finite deadline is a true terminal state, so time_outs is intentionally absent.
"""
from __future__ import annotations

import torch
from rsl_rl.env import VecEnv
from tensordict import TensorDict


class RslVecEnv(VecEnv):
    def __init__(self, env):
        self.env = env
        self.num_envs, self.num_actions = env.num_envs, 16
        self.device = env.device
        self.max_episode_length = env.config.episode_steps
        self.cfg = env.config.to_dict()
        self.total_vector_steps = 0
        self.outcomes = {k: 0 for k in ("successes", "drops", "deadlines")}
        self.reward_sum = 0.0
        self.episode_returns = torch.zeros(self.num_envs, device=self.device)
        self.completed_returns = []
        # OnPolicyRunner queries observations, but does not call reset.
        self.env.reset()

    @property
    def episode_length_buf(self):
        return self.env._steps

    @episode_length_buf.setter
    def episode_length_buf(self, value):
        self.env._steps.copy_(value)

    def get_observations(self):
        return TensorDict({"policy": self.env.observe()}, batch_size=[self.num_envs])

    def step(self, actions):
        obs, reward, terminated, truncated, extras = self.env.step(actions)
        if truncated.any():
            raise ValueError("Finite task unexpectedly emitted a truncation; define its bootstrap semantics first")
        reward = reward.reshape(self.num_envs)
        dones = (terminated | truncated).reshape(self.num_envs).long()
        if not torch.isfinite(obs).all() or not torch.isfinite(reward).all():
            raise FloatingPointError("Nonfinite observations or rewards")
        self.total_vector_steps += 1
        self.reward_sum += reward.sum().item()
        self.episode_returns += reward
        ids = dones.bool()
        if ids.any():
            self.completed_returns.extend(self.episode_returns[ids].cpu().tolist())
            self.episode_returns[ids] = 0
        for key in self.outcomes:
            self.outcomes[key] += int(extras["episode"][key].item())
        return TensorDict({"policy": obs}, batch_size=[self.num_envs]), reward, dones, extras

    def close(self):
        self.env.close()

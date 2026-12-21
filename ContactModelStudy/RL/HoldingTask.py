"""Separately versioned 74-observation first-arrival/17-sample holding tasks.

Both variants compute the same visible success streak; only the terminal success
rule differs. Physics, control clock, running cost and complete-success predicate
are inherited unchanged. Seventeen boundaries span sixteen 64-ms intervals.
"""
from __future__ import annotations

import numpy as np
import torch

from ContactModelStudy.RL.TrainEnv import TrainEnv

VARIANTS = ('arrival_control74_v2', 'hold17_complete74_v2')


def advance_streak(streak, first, complete, dropped, steps):
    valid = complete & ~dropped
    first = torch.where(valid & (first == 0), steps, first)
    streak = torch.where(valid, (streak + 1).clamp(max=17), torch.zeros_like(streak))
    return streak, first


class HoldingTaskEnv(TrainEnv):
    def __init__(self, config, variant, **kwargs):
        if variant not in VARIANTS or config.rollout_model != 'M2' or config.episode_steps != 150:
            raise ValueError('This qualified task version requires M2,150 steps and a named74 variant')
        self.variant = variant
        super().__init__(config, **kwargs)
        import gymnasium
        self.observation_space = gymnasium.spaces.Box(-np.inf,np.inf,(74,),np.float32)
        self._streak = torch.zeros(self.num_envs,dtype=torch.int64,device=self.device)
        self._first_arrival = torch.zeros_like(self._streak)

    def _successForTermination(self, instantaneous, dropped):
        self._streak, self._first_arrival = advance_streak(
            self._streak,self._first_arrival,instantaneous,dropped,self._steps)
        self._latest_first = self._first_arrival.clone()
        self._latest_streak = self._streak.clone()
        return instantaneous if self.variant == VARIANTS[0] else (self._streak >= 17) & ~dropped

    def _observe(self):
        base=super()._observe()
        return torch.cat((base,self._streak[:,None].float()/17),dim=1)

    def _resetWorlds(self, ids):
        super()._resetWorlds(ids)
        index=torch.as_tensor(ids,dtype=torch.long,device=self.device)
        self._streak[index]=0
        self._first_arrival[index]=0

    def step(self, actions):
        obs,reward,terminated,truncated,info=super().step(actions)
        if 'finished' in info:
            ids=info['finished']['ids']
            info['finished']['first_arrival_steps']=self._latest_first[ids].clone()
            info['finished']['success_streak_samples']=self._latest_streak[ids].clone()
        return obs,reward,terminated,truncated,info

    def describe(self):
        value=super().describe()
        value.update(observation_profile='sim_world73_plus_success_streak74_v2',
                     task_variant=self.variant,observation_size=74,
                     terminal_success_samples=1 if self.variant==VARIANTS[0] else 17,
                     holding_elapsed_seconds=0 if self.variant==VARIANTS[0] else 1.024,
                     streak_predicate='original complete-success, drop overrides; sampled64ms boundaries')
        return value

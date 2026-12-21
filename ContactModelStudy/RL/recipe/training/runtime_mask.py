"""Exclude invalid transitions from PPO, GAE, and both observation normalizers."""
import torch
from local_transition_mask import LocalTransitionMask


class RuntimeMask(LocalTransitionMask):
    def __init__(self, alg, max_invalid_fraction=0.02):
        super().__init__(alg, max_invalid_fraction=max_invalid_fraction)
        for model in (alg.actor, alg.critic):
            original = model.update_normalization

            def update(obs, original=original):
                if bool(self.valid.all()):
                    return original(obs)
                if len(obs) != self.valid.numel():
                    raise ValueError('Unexpected normalizer batch layout')
                return original(obs[self.valid.flatten()])

            model.update_normalization = update

    def process(self, obs, rewards, dones, extras):
        invalid = extras.get('technical_invalid')
        if invalid is not None and bool(invalid.any()):
            pre = extras.get('pre_boundary_valid')
            if pre is None or bool((invalid & ~pre).any()):
                raise ValueError('Unknown pre-censor state: reject uncommitted update')
            if not torch.isfinite(self.alg.transition.values).all():
                raise FloatingPointError('Nonfinite pre-censor value')
        return super().process(obs, rewards, dones, extras)


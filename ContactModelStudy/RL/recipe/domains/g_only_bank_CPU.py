"""Pure CPU G-only assignments, paired with the existing PG geometry draws."""
import numpy as np

MODELS = ('M1', 'M2', 'M3', 'M4', 'M6')
SEEDS = (21023, 21047, 21071)


def bank_for(model, n, seed):
    assert model in MODELS and seed in SEEDS and n % 4096 == 0
    latent = np.random.default_rng(np.random.SeedSequence([20261118, seed, 431])).uniform(size=(2048, 5))
    physical = np.tile(np.array([1, 1, 1, .008 if model == 'M1' else .02, 1], np.float32), (2048, 1))
    physical[:, 2] = .95 + .10 * latent[:, 2]
    physical = np.repeat(physical, 2, axis=0)
    mesh = np.random.default_rng(np.random.SeedSequence([20261121, seed, 982])).integers(0, 9, 4096)
    rows = np.arange(n) % 4096
    return physical[rows], mesh[rows]

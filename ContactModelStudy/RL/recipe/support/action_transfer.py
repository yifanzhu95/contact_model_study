"""An explicit, optional transfer of the reference controller's anti-windup idea.

The native physics and task files remain unchanged. This candidate limits lead
at CONTROL boundaries only; it does not reproduce the reference's per-physics-
substep clamp, interpolation, servo or action normalization.
"""
from __future__ import annotations

import copy

import torch

BASELINE = "baseline"
LEAD015 = "lead015"
PROFILES = {
    BASELINE: {
        "name": BASELINE,
        "action_profile": "latent_target_delta_v1",
        "max_command_lead_rad": None,
        "clamp_timing": "none",
    },
    LEAD015: {
        "name": LEAD015,
        "action_profile": "latent_target_delta_lead015_control_v1",
        "max_command_lead_rad": 0.15,
        "clamp_timing": "before_each_control_step",
    },
}


def method_spec(name):
    if name not in PROFILES:
        raise ValueError(f"Unknown action transfer: {name}")
    return copy.deepcopy(PROFILES[name])


class LeadLimitedCodec:
    """Clamp the EMITTED command; TrainEnv stores that same command as its state.

    There is no second, hidden, unclamped integrator to unwind. The old tanh,
    target rate, interval, actuator bounds and raw PPO action storage stay intact.
    """

    def __init__(self, original, measured_positions, max_lead=0.15):
        if not 0 < max_lead < float("inf"):
            raise ValueError("A finite positive lead limit is required")
        self.original = original
        self.measured_positions = measured_positions
        self.lower, self.upper, self.delta = original.lower, original.upper, original.delta
        self.max_lead = float(max_lead)
        self.calls = self.clipped_joint_commands = self.joint_commands = 0
        self.max_applied_pre_step_lead = 0.0

    def decode(self, latent, previous):
        proposed = self.original.decode(latent, previous)
        q = self.measured_positions()
        if q.shape != previous.shape or not torch.isfinite(q).all():
            raise ValueError("Measured joints must be finite and match the command layout")
        lower = torch.maximum(self.lower, q - self.max_lead)
        upper = torch.minimum(self.upper, q + self.max_lead)
        if (lower > upper).any():
            raise ValueError("No command can satisfy both actuator and measured-lead bounds")
        command = torch.clamp(proposed, lower, upper)
        # Statistics refer to the pre-step measured joint position, not the
        # position reached after 16 physics substeps under a held command.
        self.calls += 1
        self.clipped_joint_commands += int((command != proposed).sum())
        self.joint_commands += command.numel()
        self.max_applied_pre_step_lead = max(
            self.max_applied_pre_step_lead, float((command - q).abs().max()))
        return command

    def diagnostics(self):
        return dict(decode_calls=self.calls,
                    joint_commands=self.joint_commands,
                    clipped_joint_commands=self.clipped_joint_commands,
                    max_applied_pre_step_lead_rad=self.max_applied_pre_step_lead,
                    constraint_scope="pre-control-step only; not a post-step or continuous bound")


def install_action_transfer(core, method):
    """Install after native construction and before reset; do not alter bank rows."""
    spec = method_spec(method)
    if method == BASELINE:
        return spec
    ids = core.encoder.q_ids
    bank_q = torch.as_tensor(core.bank_q, device=core.device)[:, ids]
    bank_u = torch.as_tensor(core.bank_u, device=core.device)
    if float((bank_u - bank_q).abs().max()) > spec["max_command_lead_rad"] + 1e-6:
        raise ValueError("Bank commands exceed this lead limit; no silent reset projection allowed")
    original = core.codec
    core.codec = LeadLimitedCodec(original, lambda: core._state()[0][:, ids],
                                  spec["max_command_lead_rad"])
    core.encoder.codec = core.codec
    return spec


def describe_transfer(core, method):
    result = core.describe()
    spec = method_spec(method)
    result.update(action_profile=spec["action_profile"], action_transfer=spec,
                  reward_objective_changed=False, domain_randomization=None)
    return result

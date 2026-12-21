"""Retain original task bookkeeping and label engineering exclusions explicitly."""
import masked_goal_env
from recipe_env import Env as OriginalEnv


class RuntimeEnv(OriginalEnv):
    def step(self, actions):
        original=masked_goal_env.append

        def labelled(path, record):
            if path.name == 'excluded_partial_episodes.jsonl':
                event=self.env.runtime_guard.latest_event
                record=dict(record,reason='runtime_envelope_or_nonfinite_transition',
                            independent_simulator_artifact_proof=False,
                            finite_envelope_worlds=event['finite_envelope_worlds'] if event else [],
                            nonfinite_physics_worlds=event['nonfinite_physics_worlds'] if event else [],
                            runtime_evidence=event['evidence'] if event else None,
                            static_domain_removed=False,
                            previously_committed_prefix_undone=False)
            return original(path,record)

        masked_goal_env.append=labelled
        try:
            return super().step(actions)
        finally:
            masked_goal_env.append=original


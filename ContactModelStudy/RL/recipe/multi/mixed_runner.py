"""Unchanged RuntimeRunner collection/PPO, with multi-backend atomic state."""
from pathlib import Path
import json,shutil
import torch
from workspace import write,append,sha,utc
from runtime_runner import RuntimeRunner,cpu_copy
from train import previous
from mixed_metrics import MODELS,plateau


class MixedRunner(RuntimeRunner):
    def persist(self,kind='learning_or_initial'):
        e=self.env;u=self.completed_updates
        self.metadata.update(cumulative_valid_PPO_transitions=int(e.valid_controls_per_world.sum()),
            cumulative_numerical_transition_exclusions=int(e.invalid_controls_per_world.sum()))
        slot=u%2;folder=self.output/'commits';folder.mkdir(exist_ok=True)
        cp=folder/f'slot{slot}.pt';tmp=cp.with_suffix('.tmp.pt');self.save(tmp);tmp.replace(cp)
        parts={}
        for pool,model,child,g in zip(e.pool_ids,e.model_labels,e.envs,e.guards):
            c=child.env
            parts[pool]=dict(model=model,logical_world_ids=getattr(c,'layout_world_ids',None),qpos=c.sim.GetState()[0],qvel=c.sim.GetState()[1],
                activation=c.sim.GetActivation(),control=c.sim.GetControl(),
                env=cpu_copy(previous.take(child,previous.ENV_KEYS+['history','valid_controls_per_world','invalid_controls_per_world','quality_totals'])),
                core=cpu_copy(previous.take(c,previous.CORE_KEYS+['goal_ids','previous_action'])),
                events=cpu_copy(vars(c.events)),codec=cpu_copy(previous.take(c.codec,['calls','stats'])),
                guard_control=g.control,static_domain_sha256=__import__('hashlib').sha256(c.dr_bank.tobytes()).hexdigest())
        state=dict(by_pool=parts,logger=cpu_copy(previous.take(self.logger,previous.LOGGER_KEYS)),rng=cpu_copy(previous.rng_get()),
            backend_hidden_state_saved=False,completed_updates=u)
        p=folder/f'slot{slot}_state.pt';t=p.with_suffix('.tmp.pt');torch.save(state,t);t.replace(p)
        if u:
            by={}
            for m in MODELS:
                children=[child for label,child in zip(e.model_labels,e.envs) if label==m]
                valid=sum(int(child.valid_controls_per_world.sum()) for child in children)
                excluded=sum(int(child.invalid_controls_per_world.sum()) for child in children)
                prior=getattr(self,'_last_counts',{}).get(m,(0,0))
                by[m]=dict(e.last_committed_by_model[m],attempted=sum(child.num_envs for child in children)*self.cfg['num_steps_per_env'],
                    valid=valid-prior[0],excluded=excluded-prior[1],cumulative_valid=valid,cumulative_excluded=excluded,
                    censored_episodes=sum(child.totals['technical_censored_episodes'] for child in children))
            self._last_counts={m:(d['cumulative_valid'],d['cumulative_excluded']) for m,d in by.items()}
            append(self.output/'model_updates.jsonl',dict(UTC=utc(),completed_updates=u,by_model=by))
        write(self.output/'committed.json',dict(UTC=utc(),completed_updates=u,
            checkpoint=str(cp),checkpoint_sha256=sha(cp),state=str(p),state_sha256=sha(p),
            backend_hidden_state_saved=False,visible_state_and_learning_atomic=True,
            commit_kind=kind,model_counts={m:sum(child.num_envs for label,child in zip(e.model_labels,e.envs) if label==m) for m in MODELS}))
        if u%50==0:
            frozen=self.output/'snapshots'/f'u{u:06d}'
            if not frozen.exists():
                frozen.mkdir(parents=True)
                shutil.copy2(cp,frozen/'checkpoint.pt');shutil.copy2(p,frozen/'paired_state.pt')
                write(frozen/'manifest.json',dict(update=u,phase='DR',checkpoint_sha256=sha(frozen/'checkpoint.pt'),
                    state_sha256=sha(frozen/'paired_state.pt'),full_optimizer_normalizers_RNG=True))
        if u==2 and not (self.output/'first_two_admission.json').exists():
            from verify_mixed_CPU import verify
            verify(self.output)
            write(self.output/'first_two_admission.json',dict(status='pass',cold_updates=2,
                continued_in_same_process=True,five_models_in_each_update=True,
                no_world_optimizer_or_normalizer_reset=True))


def on_commit(runner,record):
    u=runner.completed_updates
    if u%50:return False
    rows=[json.loads(s) for s in (runner.output/'model_updates.jsonl').read_text().splitlines()]
    review=plateau(rows,u)
    write(runner.output/'adaptive_review.json',dict(UTC=utc(),**review))
    return review['plateau']

"""Byte-copy a nonperiodic FINAL export to its dose-specific actor filename.

The trainer already writes actor.pt at every final target. Periodic exports
have actor_u*.pt names. This helper never reexports/forwards/changes weights.
"""
from workspace import *
import shutil


def ensure_final_actor(training):
    directory=Path(training['directory']);u=training['completed_updates']
    target=directory/f'actor_u{u:04d}.pt'
    if target.exists():return target
    source=directory/'actor.pt';metadata=json.loads((directory/'manifest.json').read_text())['metadata']
    import torch
    extra={'contract.json':''};actor=torch.jit.load(str(source),map_location='cpu',_extra_files=extra)
    contract=json.loads(extra['contract.json']);del actor
    assert contract['completed_updates']==u
    assert contract['cumulative_transitions']==u*metadata['num_envs']*metadata['rollout']
    digest=sha(source);shutil.copyfile(source,target);assert sha(target)==digest and sha(source)==digest
    write(directory/'final_actor_alias.json',dict(UTC=utc(),source=str(source),target=str(target),
        sha256=digest,completed_updates=u,cumulative_controls=contract['cumulative_transitions'],
        method='exactbytecopyofexistingfinalJIT;noreexport,noforward,nochangednormalizerorweights',
        helper_source_sha256=sha(__file__)))
    return target

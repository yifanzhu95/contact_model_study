"""Fixed-model-weight reporting and original per-model DR plateau tests."""
from adaptive_stability import assess
MODELS=('M1','M2','M3','M4','M6')

def summary(rows):
    groups={m:dict(episodes=0,arrivals=0,return_sum=0.,attempted=0,valid=0,excluded=0) for m in MODELS}
    for row in rows:
        for m,d in row['by_model'].items():
            for k in groups[m]:groups[m][k]+=d.get(k,0)
    for d in groups.values():
        n=d['episodes'];d.update(SR=d['arrivals']/n if n else None,
            mean_episode_return=d['return_sum']/n if n else None,
            exclusion_fraction=d['excluded']/d['attempted'] if d['attempted'] else None)
    complete=all(d['episodes'] for d in groups.values())
    return dict(by_model=groups,macro_SR=sum(d['SR'] for d in groups.values())/5 if complete else None,
        macro_mean_episode_return=sum(d['mean_episode_return'] for d in groups.values())/5 if complete else None,
        minimum_model_SR=min(d['SR'] for d in groups.values()) if complete else None,
        model_reporting_weights={m:.2 for m in MODELS})

def plateau(rows,target):
    by={m:{} for m in MODELS}
    for row in rows:
        for m,d in row['by_model'].items():by[m][row['completed_updates']]={k:d[k] for k in ('episodes','arrivals','return_sum')}
    reviews={m:assess(by[m],target,'DR',1) for m in MODELS}
    stable=all(d['plateau'] for d in reviews.values())
    return dict(completed_updates=target,window_updates=300,by_model=reviews,
        plateau=stable,complete_evidence=all(d['complete_evidence'] for d in reviews.values()),
        status='all_models_plateau' if stable else 'continue_or_insufficient_evidence',
        mastery_threshold_added=False,SR95_gate=False)

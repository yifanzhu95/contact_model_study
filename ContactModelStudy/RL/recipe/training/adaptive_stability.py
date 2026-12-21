"""Pure CPU stopping calculation. No fitting across recipe/stage boundaries."""
import math

def assess(rows, target, phase='nominal', semantic_start=1):
    width=500 if phase=='nominal' else 300
    first=target-width+1
    selected=[rows.get(u) for u in range(first,target+1)]
    complete=first>=semantic_start and all(r is not None for r in selected)
    result=dict(phase=phase,window_updates=width,first_update=first,last_update=target,
        semantic_start=semantic_start,complete_evidence=False,plateau=False,status='incomplete_evidence',bins=[])
    if not complete:return result
    for r in selected:
        if r['episodes']<0 or not 0<=r['arrivals']<=r['episodes'] or not math.isfinite(r['return_sum']):
            raise ValueError('Invalid committed aggregate')
    def window(seq,lo,hi):
        n=sum(r['episodes'] for r in seq);a=sum(r['arrivals'] for r in seq)
        return dict(first_update=lo,last_update=hi,episodes=n,arrivals=a,
            SR=a/n if n else None,mean_episode_return=sum(r['return_sum'] for r in seq)/n if n else None)
    bins=[window(selected[j:j+50],first+j,first+j+49) for j in range(0,width,50)]
    result['bins']=bins
    if any(b['episodes']==0 for b in bins):return result
    whole=window(selected,first,target);scale=max(abs(whole['mean_episode_return']),1.)
    def drift(kind):
        positive=[(i,r) for i,r in enumerate(selected) if r['episodes']]
        n=sum(r['episodes'] for i,r in positive)
        xm=sum(i*r['episodes'] for i,r in positive)/n
        ym=sum(r['arrivals'] if kind=='SR' else r['return_sum'] for i,r in positive)/n
        den=sum(r['episodes']*(i-xm)**2 for i,r in positive)
        return sum((i-xm)*((r['arrivals'] if kind=='SR' else r['return_sum'])-r['episodes']*ym) for i,r in positive)/den*(width-1) if den else 0.
    sr_range=max(b['SR'] for b in bins)-min(b['SR'] for b in bins)
    reward_range=(max(b['mean_episode_return'] for b in bins)-min(b['mean_episode_return'] for b in bins))/scale
    sr_drift=drift('SR');reward_drift=drift('reward')/scale
    stable=sr_range<=.01 and abs(sr_drift)<=.01 and reward_range<=.02 and abs(reward_drift)<=.02
    result.update(complete_evidence=True,whole_window=whole,SR_range=sr_range,SR_fitted_drift=sr_drift,
        reward_relative_range=reward_range,reward_relative_fitted_drift=reward_drift,reward_scale=scale,
        plateau=stable,status=('plateau_at_100' if whole['arrivals']==whole['episodes'] else 'plateau_below_100') if stable else 'continue_not_stable',
        eval_eligible=True,eval_gate='all platform endpoints evaluated; trainSR95 gate removed by explicit user authorization')
    return result

def eval_gate(rows,target,phase,semantic_start=1):
    a=assess(rows,target,phase,semantic_start)
    return bool(a.get('complete_evidence') and a.get('whole_window',{}).get('SR',0)>=.95)

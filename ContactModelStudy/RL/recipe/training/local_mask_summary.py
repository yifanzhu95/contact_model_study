"""Committed valid-control accounting for the experimental censor protocol."""
from workspace import *
import numpy as np


def summarize(env,updates,rollout,save=True):
    core=env.env;valid=env.valid_controls_per_world.detach().cpu().numpy();invalid=env.invalid_controls_per_world.detach().cpu().numpy();planned=valid+invalid
    np.testing.assert_array_equal(planned,np.full(env.num_envs,updates*rollout,dtype=np.int64))
    edges=np.linspace(.1,1.9,19);all_hist=np.histogram(core.dr_bank[:,1],bins=edges,weights=planned)[0];valid_hist=np.histogram(core.dr_bank[:,1],bins=edges,weights=valid)[0]
    fractions=np.divide(valid_hist,all_hist,out=np.ones(18),where=all_hist>0);total=int(planned.sum());valid_total=int(valid.sum());fraction=valid_total/total if total else None
    initial=env.output/'domain_bank.npz'
    if initial.exists():
        with np.load(initial,allow_pickle=False) as archive:np.testing.assert_array_equal(archive['physical'],core.dr_bank)
    result=dict(UTC=utc(),status='committed_training_controls' if total else 'initial_no_learning_yet',scheduled_control_slots=total,valid_PPO_transitions=valid_total,excluded_numerical_transitions=int(invalid.sum()),valid_fraction=fraction,friction_bin_edges=edges.tolist(),planned_controls_by_friction=all_hist.tolist(),valid_controls_by_friction=valid_hist.tolist(),valid_fraction_by_friction=fractions.tolist(),physical_parameter_bank_unchanged=True,physical_parameter_resampling=False,main_selection_eligible=None,coverage_rule='No percentage gate; report actual exclusion and conditional exposure by domain.',completed_ordinary_episodes=env.totals['episodes'],ordinary_drops=env.totals['drops'],technical_censored_episodes=env.totals['technical_censored_episodes'],technical_censored_by_goal=env.totals['technical_censored_by_goal'],interpretation='Undefinedphysicscontinuationsarecensored, notdeclaredordinaryfailuresorsuccesses. Validsegmentsbootstrapatthepre-censorcriticvalue. Censoredepisodesandvalidtransitionfractionaredifferentquantities; bothare reported.',source_sha256=sha(__file__))
    if os.environ.get('RL_M1_ORIGINAL_PARENT_STATE'):
        import torch
        parent=torch.load(os.environ['RL_M1_ORIGINAL_PARENT_STATE'],map_location='cpu',weights_only=False)
        base_invalid=parent['env'].get('invalid_controls_per_world',torch.zeros(env.num_envs,dtype=torch.int64)).numpy()
        dr_invalid=invalid-base_invalid;dr_planned=np.full(env.num_envs,(updates-int(os.environ['RL_M1_NOMINAL_UNITS']))*rollout,dtype=np.int64)
        assert np.all(dr_invalid>=0) and np.all(dr_invalid<=dr_planned)
        bins=np.array([.1,.2,.4,.6,1.,1.9]);den=np.histogram(core.dr_bank[:,1],bins=bins,weights=dr_planned)[0];exc=np.histogram(core.dr_bank[:,1],bins=bins,weights=dr_invalid)[0]
        result['DR_only_exposure']=dict(scheduled=int(dr_planned.sum()),excluded=int(dr_invalid.sum()),exclusion_fraction=float(dr_invalid.sum()/dr_planned.sum()) if dr_planned.sum() else None,friction_edges=bins.tolist(),scheduled_by_friction=den.tolist(),excluded_by_friction=exc.tolist(),exclusion_fraction_by_friction=np.divide(exc,den,out=np.full(len(exc),np.nan),where=den>0).tolist(),nominal_prefix_excluded=True,interpretation='Valid exposure is conditional on numerical validity, not unbiased original DR.')
    if save:write(env.output/'local_mask_summary.json',result)
    return result

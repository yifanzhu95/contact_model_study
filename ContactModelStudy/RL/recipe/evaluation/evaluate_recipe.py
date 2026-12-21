from workspace import *
import argparse,time,numpy as np,torch,warp as wp
from runtime_unified_v2 import load_runtime
from recipe_env import Core,RecipeGuard

def main():
    p=argparse.ArgumentParser();p.add_argument('--actor',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--model',default='M5');p.add_argument('--starts',type=int,default=32);p.add_argument('--envs',type=int,default=640);p.add_argument('--bank',type=Path);p.add_argument('--trace',action='store_true');p.add_argument('--evaluation-phase',choices=['nominal','DR'],default='nominal');a=p.parse_args()
    assert a.evaluation_phase=='nominal' or a.model in ['M2','M6'],'M5 transfer remains its fixed full nominal evaluation world'
    out=a.output;out.mkdir(parents=True,exist_ok=True)
    if (out/'result.json').exists():return
    load_runtime(P/'runtime_lock_v1.json');__import__('calibrated_runtime').install();torch.set_num_threads(4);wp.init();start=time.monotonic()
    extra={'contract.json':''};actor=torch.jit.load(str(a.actor),map_location='cuda:0',_extra_files=extra).eval();md=json.loads(extra['contract.json']);spec=md['spec'];spec['task']['success_terminal']=False
    original_bank=a.bank or OUT/'initialization_xy/validation.npz'
    with np.load(original_bank) as z:original_ready=z['ready'].copy();safe={k:z[k].copy() for k in z.files}
    if not original_ready.all():
        assert original_ready.any(),'No ready starts: report preparation failure for all cases, never run actor'
        first_ready=np.flatnonzero(original_ready)[0]
        for key in ['qpos','qvel','control']:safe[key][~original_ready]=safe[key][first_ready]
        safe['ready'][:]=True;safe_path=out/'technical_padding_bank.npz';np.savez_compressed(safe_path,**safe);a.bank=safe_path
    core=Core(spec,a.evaluation_phase,a.envs,77731,split='validation',bank=a.bank,model=a.model);core.auto_reset=False;core.isolate_evaluation_numerics=True;core.reset()
    try:
        if a.model=='M5':
            if core.substep_lead:
                # Capture substep emission together with the original Kamino calls.
                from action_interface_v2 import _live
                endpoint=wp.clone(core.sim.DeviceState().ctrl);ids=wp.array(core.encoder.q_ids.cpu().numpy(),dtype=int,device='cuda:0');lower=wp.from_torch(core.codec.lower.contiguous());upper=wp.from_torch(core.codec.upper.contiguous());stats=wp.zeros(2,dtype=wp.int64,device='cuda:0')
                native=core.sim.Step_GPU;original=core.sim.SetControl
                def set_control(u):original(u);wp.copy(endpoint,core.sim.DeviceState().ctrl)
                def step(steps=1):
                    assert steps==16
                    for k in range(16):
                        wp.launch(_live,dim=endpoint.shape,inputs=[endpoint,core.sim.DeviceState().qpos,ids,lower,upper,spec['action']['lead_rad']],outputs=[core.sim.DeviceState().ctrl,stats],device='cuda:0');native(1)
                core.sim.SetControl=set_control;core.sim.Step_GPU=step
            from m5_graph import install
            graph=install(core);assert graph['enabled'],'CUDA Graph required: no eager fallback'
        else:guard=RecipeGuard(core,out);graph=dict(enabled=guard.graph is not None)
        np.savez_compressed(out/'evaluation_domains.npz',physical=getattr(core,'dr_bank',np.empty((0,0))),mesh_indices=getattr(core,'mesh_indices',np.full(a.envs,4)))
        from execution_identity import describe
        write(out/'manifest.json',dict(actor=str(a.actor),actor_sha256=sha(a.actor),metadata=md,model=a.model,evaluation_runtime=describe(),evaluation_physics_phase=a.evaluation_phase,physical_DR=a.evaluation_phase=='DR',mesh_DR=a.evaluation_phase=='DR',domain_seed=77731,evaluation_source_sha256=sha(__file__),bank=str(core.bank_path),bank_sha256=core.bank_sha,original_bank=str(original_bank),original_bank_sha256=sha(original_bank),preparation_failed_starts=int((~original_ready[:a.starts]).sum()),cases=a.starts*20,envs=a.envs,graph=graph,strict='original ever post-action1..500',stable='strict16 controls and no later drop'))
        rows=np.repeat(np.arange(a.starts),20);gids=np.tile(np.arange(20),a.starts);records=[]
        for bi,first in enumerate(range(0,len(rows),a.envs)):
            path=out/f'batch{bi:03d}.npz'
            if path.exists():
                with np.load(path) as z:records.append({k:z[k].copy() for k in z.files if not k.startswith('trace_')})
                continue
            ix=np.arange(first,min(first+a.envs,len(rows)));n=len(ix);rr=np.pad(rows[ix],(0,a.envs-n),mode='edge');gg=np.pad(gids[ix],(0,a.envs-n),mode='edge')
            core.fixed_cases=(rr,gg);raw,_=core.reset();h=spec['observation']['history_frames'];history=raw[:,None,:].repeat(1,h,1)
            active=(np.arange(a.envs)<n)&original_ready[rr];ever=np.zeros(a.envs,bool);technical=np.zeros(a.envs,bool);dropped=np.zeros(a.envs,bool);stable=np.zeros(a.envs,bool);streak=np.zeros(a.envs,int);firsthit=np.full(a.envs,-1,int);last=np.zeros(a.envs,bool);ejection=np.zeros(a.envs,bool);traces={k:[] for k in ['qpos','qvel','control','action','strict']};endstep=np.full(a.envs,-1,int);last_live={}
            for t in range(1,501):
                stepping=active.copy()
                with torch.inference_mode():
                    action=actor(history.reshape(a.envs,-1));action[torch.as_tensor(~active,device=core.device)]=0
                    raw,done,b=core.step(action);history=torch.cat([history[:,1:],raw[:,None,:]],1) if h>1 else raw[:,None,:].clone()
                bad=b['technical'].cpu().numpy()&active;technical|=bad;endstep[bad]=t;active[bad]=False
                strict=b['strict'].cpu().numpy();drop=b['drop'].cpu().numpy();fresh=active&strict&~ever;firsthit[fresh]=t;ever|=active&strict;streak=np.where(active&strict,streak+1,np.where(active,0,streak));stable|=active&(streak>=16)
                q=b['qpos'].cpu().numpy();v=b['qvel'].cpu().numpy();pgoal=b['goals'].cpu().numpy()[:,:3]
                ejection|=active&ever&((np.linalg.norm(q[:,16:19]-pgoal,axis=1)>.08)|(np.linalg.norm(v[:,16:19],axis=1)>1)|drop)
                ended=active&done.cpu().numpy().astype(bool);dropped|=ended&drop;last[ended]=strict[ended];endstep[ended]=t;active[ended]=False
                if a.trace:
                    # Inactive worlds still exist in batched physics. Their
                    # post-termination motion is not part of the episode video.
                    for k,value in [('qpos',q),('qvel',v),('control',b['control'].cpu().numpy()),('action',action.cpu().numpy()),('strict',strict)]:
                        if k not in last_live:last_live[k]=value.copy()
                        else:last_live[k][stepping]=value[stepping]
                        if t%3==1:traces[k].append(last_live[k][:n].copy())
                if t%100==0:write(out/'active_batch.json',dict(UTC=utc(),batch=bi,control=t,arrivals=int(ever[:n].sum()),active=int(active.sum())))
                if not active.any():break
            record=dict(case_index=ix,bank_row=rows[ix],goal_id=gids[ix],preparation_failed=~original_ready[rows[ix]],strict_arrival=ever[:n],stable=(stable&~dropped&~technical)[:n],drop=dropped[:n],postarrival_drop=(ever&dropped)[:n],ejection=ejection[:n],technical=technical[:n],final_strict=last[:n],first_hit=firsthit[:n],termination_step=endstep[:n])
            np.savez_compressed(path,**record,**{'trace_'+k:np.stack(vv) for k,vv in traces.items() if vv});records.append(record)
        collected={k:np.concatenate([r[k] for r in records]) for k in records[0]};np.savez_compressed(out/'case_results.npz',**collected)
        result=dict(status='pass',UTC=utc(),cases=len(rows),strict_arrival=float(collected['strict_arrival'].mean()),stable=float(collected['stable'].mean()),drop=float(collected['drop'].mean()),postarrival_drop=float(collected['postarrival_drop'].mean()),ejection=float(collected['ejection'].mean()),technical=int(collected['technical'].sum()),arrival_upper=float((collected['strict_arrival']|collected['technical']).mean()),planned_denominator_retained=True,final_strict=float(collected['final_strict'].mean()),elapsed_seconds=time.monotonic()-start,by_goal=[dict(goal=g,cases=int((collected['goal_id']==g).sum()),arrival=float(collected['strict_arrival'][collected['goal_id']==g].mean())) for g in range(20)])
        write(out/'result.json',result);print(json.dumps(result),flush=True)
    finally:core.close()
if __name__=='__main__':main()

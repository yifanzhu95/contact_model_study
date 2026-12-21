"""Partition exactly the original M3 mesh draws to its shared mesh-ID layout."""
import numpy as np,torch
from recipe_env import Core
from workspace import sha
from ContactModelStudy.RL.MpcAligned import readback

def mesh_partitions(n,seed):
    indices=np.random.default_rng(np.random.SeedSequence([20261121,seed,982])).integers(0,9,4096)[:n]
    return [(k,np.flatnonzero(indices==k)) for k in range(9) if np.any(indices==k)]

class M3MeshCore(Core):
    def __init__(self,spec,n,seed,world_ids,mesh_index):
        self.layout_world_ids=np.asarray(world_ids,np.int64)
        self.layout_mesh_index=int(mesh_index)
        assert len(self.layout_world_ids)==n
        super().__init__(spec,'DR',n,seed)

    def _settle(self,q,v,u):
        from domain_v1 import bank_for
        from m3_adapter import apply
        import mesh_bank
        bank=bank_for('M3','PGK',4096,self.assignment_seed)
        latent=np.random.default_rng(np.random.SeedSequence([20261121,self.assignment_seed,431])).uniform(.1,1.9,2048)
        bank[:,1]=np.repeat(latent,2)
        np.testing.assert_array_equal(bank[::2],bank[1::2])
        b=bank[self.layout_world_ids].copy()
        self.mesh_details=mesh_bank.apply(self,np.full(self.num_envs,self.layout_mesh_index,dtype=int))
        # m3_adapter delegates P/G assignment with neutral solref, then assigns
        # its actual native stiffness/damping from the original selected bank.
        self.layout_partition_source_bank=b.copy();self.layout_partition_source_bank[:,3:]=[.02,1.]
        apply(self,b)
        self.dr_details.update(canonical_support=4096,canonical_world_ids=self.layout_world_ids.tolist(),
            layout_partition_only=True,mesh_index=self.layout_mesh_index,
            friction_multiplier_range=[.1,1.9],sampled_domains_replaced=False)
        return self.bank_q.copy(),self.bank_v.copy()

    def _resetWorlds(self,ids):
        # Same original reset sampler, addressed by the original model-local
        # world ID rather than its internal mesh-pool index.
        ids=np.asarray(ids,np.int64);self.episode_index[ids]+=1;rows=[];gids=[]
        for w in ids:
            logical=int(self.layout_world_ids[w]);e=int(self.episode_index[w]);tag={'train':1,'validation':2,'test':3,'diagnostic_grid':4}[self.split]
            rr=np.random.default_rng(np.random.SeedSequence([20261121,self.assignment_seed,tag,391,logical,e]))
            rows.append(int(rr.integers(len(self.bank_q))))
            gr=np.random.default_rng(np.random.SeedSequence([20261121,self.assignment_seed,tag,829,logical,e//20]))
            gids.append(int(gr.permutation(20)[e%20]))
        rows=np.asarray(rows);gids=np.asarray(gids)
        if self.fixed_cases is not None:rows=self.fixed_cases[0][ids];gids=self.fixed_cases[1][ids]
        q,v,u=self.bank_q[rows],self.bank_v[rows],self.bank_u[rows]
        self.sim.ResetWorlds(ids,q,v,u);self.sim.SetActivation(self.bank_act[rows],ids)
        aq,av=self.sim.GetState();au=self.sim.GetControl()
        errors=readback(aq[ids],av[ids],au[ids],q,v,u)
        self.last_reset_evidence=dict(ids=ids.copy(),rows=rows.copy(),goal_ids=gids.copy(),errors=errors)
        self.bank_rows[ids]=rows;ix=torch.as_tensor(ids,device=self.device)
        self.goal_ids[ix]=torch.as_tensor(gids,device=self.device);self._goals[ix]=self.goal_table[self.goal_ids[ix]]
        self._target[ix]=torch.as_tensor(u,dtype=torch.float32,device=self.device);self._steps[ix]=0

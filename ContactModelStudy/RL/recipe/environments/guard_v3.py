"""Separate solver-limit diagnostics from hard capacity faults; native physics unchanged."""
from guard_v1 import Guard as OriginalGuard, LocalNumericalFault, CapacityFault, observe, wp, np, arrays
from campaign_paths import Path,write,append,sha,utc
import importlib

@wp.kernel
def classify_capacity(nacon:wp.array(dtype=int),nefc:wp.array(dtype=int),overflow:wp.array(dtype=int),
                     limitc:int,limitr:int,warning_mask:int,first:wp.array(dtype=int),peaks:wp.array(dtype=int),
                     observed:wp.array(dtype=int),first_bits:wp.array(dtype=int),first_contacts:wp.array(dtype=int),
                     first_rows:wp.array(dtype=int),warning_first:wp.array(dtype=int),warnings:wp.array(dtype=int),k:int):
    w=wp.tid();c=nacon[0];r=nefc[w];bits=overflow[w]
    wp.atomic_max(peaks,0,c);wp.atomic_max(peaks,1,r)
    observed[w]=observed[w] | bits
    warning=bits & warning_mask
    if warning!=0:
        warnings[w]=warnings[w] | warning
        if warning_first[w]<0:warning_first[w]=k
    hard_bits=bits & (~warning_mask)
    if (c>limitc or r>=limitr or hard_bits!=0) and first[w]<0:
        first[w]=k;first_bits[w]=bits;first_contacts[w]=c;first_rows[w]=r

class Guard(OriginalGuard):
    def __init__(self,core,out,mode):
        device=core.sim.config.device;n=core.num_envs
        namespace=importlib.import_module(type(core.sim.d).__module__)
        enum=getattr(namespace,'OverflowType',None)
        self.warning_mask=0
        self.warning_names={}
        # Derive bits from the actual backend, rather than assuming M1/M6 share an enum.
        for name in ('ITERATIONS','LS_ITERATIONS'):
            value=int(getattr(enum,name,0)) if enum is not None else 0
            if value:self.warning_mask|=value;self.warning_names[name]=value
        for key in ('observed_bits','first_overflow_bits','first_contacts','first_rows','warning_first','warning_bits'):
            setattr(self,key,wp.zeros(n,dtype=int,device=device))
        super().__init__(core,out,mode)
        write(Path(out)/'guard_contract_v3.json',dict(UTC=utc(),backend_data_module=type(core.sim.d).__module__,
            solver_warning_bits=self.warning_names,solver_warning_mask=self.warning_mask,
            hard_capacity_rule='nacon > naconmax OR nefc >= njmax OR any backend overflow bit except recognized ITERATIONS/LS_ITERATIONS',
            naconmax=int(self.d.naconmax),njmax=int(self.d.njmax),
            native_physics_substeps=16,solver_iterations_changed=False,solver_line_search_limit_changed=False,
            warnings_recorded_without_reset_or_sample_filter=True,source_sha256=sha(__file__)))

    def body(self):
        self.observed_bits.zero_();self.first_overflow_bits.zero_()
        self.first_contacts.fill_(-1);self.first_rows.fill_(-1)
        self.warning_first.fill_(-1);self.warning_bits.zero_()
        super().body()

    def observe(self,k):
        d=self.d
        wp.launch(observe,dim=self.core.num_envs,inputs=[d.qpos,d.qvel,d.qacc,d.qfrc_constraint,
            self.last['qpos'],self.last['qvel'],self.last['qacc'],self.last['qfrc_constraint'],self.first,self.flags,k],device=self.sim.config.device)
        wp.launch(classify_capacity,dim=self.core.num_envs,inputs=[d.nacon,d.nefc,d.overflow,d.naconmax,d.njmax,
            self.warning_mask,self.capfirst,self.peaks,self.observed_bits,self.first_overflow_bits,self.first_contacts,
            self.first_rows,self.warning_first,self.warning_bits,k],device=self.sim.config.device)

    def step(self,steps=1):
        if steps!=16 or self.sim._has_control_sequence:raise ValueError('Only unchanged ordinary fixed16 physics is supported')
        self.control+=1
        if self.graph is not None:wp.capture_launch(self.graph)
        else:self.body()
        bad=np.flatnonzero(self.first.numpy()>=0);cap=np.flatnonzero(self.capfirst.numpy()>=0)
        warnbits=self.warning_bits.numpy();warn=np.flatnonzero(warnbits!=0)
        if len(warn):
            first=self.warning_first.numpy()
            append(self.out/'solver_warnings.jsonl',dict(UTC=utc(),control_index=self.control,worlds=warn.tolist(),
                first_substeps=first[warn].tolist(),bits=warnbits[warn].tolist(),warning_names=self.warning_names,
                classification='solver_iteration_limit_diagnostic',native_solver_parameters_changed=False,
                samples_filtered=False,worlds_reset=False,causes_capacity_fault=False))
        if len(bad) or len(cap):
            folder=self.out/'faults'/f'control{self.control:09d}';folder.mkdir(parents=True,exist_ok=False)
            np.savez(folder/'substep.npz',worlds=bad,capacity_worlds=cap,first=self.first.numpy(),flags=self.flags.numpy(),
                capacity_first=self.capfirst.numpy(),peaks=self.peaks.numpy(),observed_overflow_bits=self.observed_bits.numpy(),
                capacity_first_overflow_bits=self.first_overflow_bits.numpy(),capacity_first_contacts=self.first_contacts.numpy(),
                capacity_first_rows=self.first_rows.numpy(),warning_first=self.warning_first.numpy(),warning_bits=warnbits,
                naconmax=np.array(int(self.d.naconmax)),njmax=np.array(int(self.d.njmax)),solver_warning_mask=np.array(self.warning_mask),
                **{f'last_finite_{key}':value.numpy()[bad] for key,value in self.last.items()})
            write(folder/'summary.json',dict(UTC=utc(),worlds=bad.tolist(),capacity_worlds=cap.tolist(),
                solver_warning_worlds=warn.tolist(),evidence_sha256=sha(folder/'substep.npz'),
                first_internal_solver_cause_known=False,guard_version=3))
            if len(cap):raise CapacityFault('Hard capacity/overflow flag; no learning commit; solver-limit warnings recorded separately')
            raise LocalNumericalFault(bad)

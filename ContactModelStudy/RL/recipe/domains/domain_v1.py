"""New paired PG/PGK bank; the frozen application formulas are reused verbatim."""
from campaign_paths import *
import numpy as np
import dr_adapter_v1 as original
def bank_for(model,arm,n,seed,corners=False):
 assert model in ('M1','M2','M3','M4','M5','M6') and arm in ('Parent','C','PG','PGK') and n%2==0
 latent=np.random.default_rng(np.random.SeedSequence([20261118,seed,431])).uniform(size=(n//2,5))
 active={'Parent':[],'C':[],'PG':[0,1,2],'PGK':list(range(5))}[arm]
 if corners:
  for j in range(n//2):
   for k,col in enumerate(active):latent[j,col]=float((j>>k)&1)
 nominal=[1,1,1,.008 if model=='M1' else .02,1]
 ranges=[(.6,1.4),(.6,1.4),(.95,1.05),(.008,.012) if model=='M1' else (.016,.024),(.8,1.2)]
 b=np.tile(np.array(nominal,dtype=np.float32),(n//2,1))
 for c in active:b[:,c]=ranges[c][0]+(ranges[c][1]-ranges[c][0])*latent[:,c]
 return np.repeat(b,2,axis=0)
def make_core(model,arm,n,seed,corners=False):
 # ALL applies exactly one mass/friction/geometry/contact assignment. Inactive
 # columns are nominal, so PG retains nominal K without compounding any scale.
 b=bank_for(model,arm,n,seed,corners)
 old=original.bank_for
 original.bank_for=lambda *a,**kw:b
 try:core=original.make_dr_core(model,'C' if arm in ('Parent','C') else 'ALL',n,seed)
 finally:original.bank_for=old
 core.dr_details.update(campaign_arm=arm,P_range=[.6,1.4],G_range=[.95,1.05],DR_seed_namespace=20261118)
 return core

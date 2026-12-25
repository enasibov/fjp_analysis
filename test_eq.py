import numpy as np, time
from sklearn.metrics import adjusted_rand_score as ari
import fjp_algos as F
F.warmup()
rng=np.random.default_rng(1)
for trial in range(5):
    n=int(rng.integers(30,150))
    X=np.vstack([rng.normal(c,0.3,(n//3,2)) for c in [(0,0),(3,0),(0,4)]])
    r={}
    r['fjp']=F.fjp_original(X)[0] if len(X)<=120 else None
    r['mfjp']=F.mfjp(X)[0]; r['ofjp']=F.ofjp(X)[0]; r['as']=F.alpha_scan(X,0.001)[0]
    r['rs']=F.rsfjp(X)[0]; r['dp']=F.dpfjp(X)[0]; r['dt']=F.dtfjp(X)[0]
    ref=r['mfjp']
    print(len(X), len(set(ref)), {k:(round(ari(ref,v),3) if v is not None else None) for k,v in r.items()})

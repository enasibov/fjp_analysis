import os
os.environ["NUMBA_NUM_THREADS"]="1"
import json, numpy as np
from sklearn.metrics import adjusted_rand_score as ARI, normalized_mutual_info_score as NMI
import fjp_algos as F
from bench import load_arff, minmax, DATA
from quality import datasets
out=[]
for name, src, f in datasets():
    X,y=load_arff(os.path.join(DATA,f)); X=minmax(X)
    a=F.dpfjp(X,True)[0]; b=F.dpfjp(X,False)[0]
    r=dict(dataset=name, same=bool(ARI(a,b)==1.0), k_triv=len(set(a.tolist())), k_nontriv=len(set(b.tolist())), ari_nontriv=ARI(y,b), nmi_nontriv=NMI(y,b))
    print(r); out.append(r)
json.dump(out,open('results/nontrivial.json','w'),indent=1)

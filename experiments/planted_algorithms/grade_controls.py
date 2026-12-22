"""Grade the extra controls. usage, from the repo root: grade_controls.py OUT_DIR"""
import sys,glob,numpy as np,re
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0,'py'); import learn_feature_table as L
def one(f):
  z=np.load(f);x,a,s=z['x'].astype(np.int64),z['answer'].astype(np.int64),z['prob']>=.5
  F=L.features(x,int(z['symbols']));pick=np.sort(np.random.default_rng(0).permutation(len(x))[:max(100,len(x)//10)])
  combo,t=L.search(F,(pick,s[pick]),a[pick][s[pick]],list(F))
  got=np.array([[t.get(q,-1) for q in zip(*r)] for r in zip(*(F[k][0].tolist() for k in combo))])
  d=s&(got>=0);cov=d.sum()/s.sum();e=(got!=a)[d].mean() if d.any() else 0
  return int(re.search(r'c(\d+)_',f)[1]),L.grade(cov,e,len(t)),np.bincount(a[s]).max()/s.sum()>=.95,combo,len(t),round(cov,3)
if __name__=='__main__':
  R=defaultdict(list)
  with ProcessPoolExecutor(4) as p:
    for r in p.map(one,sorted(glob.glob(sys.argv[1]+'/*.npz'))): R[r[0]].append(r[1:])
  for c,v in sorted(R.items()):
    n=[r for r in v if not r[1]];print(c,'constant',len(v)-len(n),'| not constant',len(n),{g:sum(r[0]==g for r in n) for g in('complete','partial','no')},[r[2:] for r in n if r[0]!='no'][:4])

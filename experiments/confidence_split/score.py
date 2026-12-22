"""Frozen 10x n-gram rules split by host confidence. Exploratory. usage: score.py DATA_DIR OUT.npz (from the repo root)"""
import numpy as np,sys
x=np.load(sys.argv[1]+'/validation_tokens.npz')['x'];z=np.load(sys.argv[2]);P,A=z['P'],z['A']
print('answers same as stored',(A==np.load(sys.argv[1]+'/validation_0000000.npy')).mean())
r=np.load('reference/benchmarks/pythia160m_natural_text/rules_123520_at_most_5_percent.npz');D=[{tuple(q[:-1]):q[-1] for q in r[f'rule{k}'].tolist()} for k in range(1,6)]
p=np.full(x.shape,-1)
for w,row in enumerate(x.tolist()):
  for i in range(128):
    for k in range(min(5,i+1),0,-1):
      t=D[k-1].get(tuple(row[i-k+1:i+1]))
      if t is not None: p[w,i]=t;break
for t in (0,.3,.5,.7,.9):
  k=P>=t;f=k&(p>=0);print(f'host prob>={t}: contexts {k.mean():.3f} rule coverage {f.sum()/k.sum():.3f} disagreement {(f&(p!=A)).sum()/f.sum():.4f}')

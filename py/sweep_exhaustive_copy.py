"""Build-time references for certify_exhaustive_copy.py: pythia-14m float32 greedy answers on the whole copy domain.

Needs a CUDA GPU and the equivalent-student domain file. usage: sweep_exhaustive_copy.py OUT.npz [DOMAIN.pt]
"""
import sys
import time

import numpy as np
import torch
from transformers import AutoModelForCausalLM,AutoTokenizer
out=sys.argv[1]
d=torch.load(sys.argv[2] if len(sys.argv) > 2 else '../student-lab/lm/fdom_C_len32.pt')
X=torch.cat([d['train'],d['heldout']]); X=X[torch.from_numpy(np.lexsort(X[:,1:5].numpy().T[::-1]).copy())]
assert len(torch.unique(X,dim=0))==160000
m=AutoModelForCausalLM.from_pretrained('EleutherAI/pythia-14m',dtype=torch.float32,attn_implementation='eager').cuda().eval()
N,L=X.shape; A=np.zeros((N,L),np.int32); P=np.zeros((N,L),np.float32); M=np.zeros((N,L),np.float32); B=np.zeros((N,L),np.int32)
t=time.time()
with torch.no_grad():
  for i in range(0,N,250):
    lg=m(X[i:i+250].cuda()).logits
    v,ix=lg.topk(2,-1); p=(v[...,0]-lg.logsumexp(-1)).exp()
    A[i:i+250]=ix[...,0].cpu(); B[i:i+250]=ix[...,1].cpu(); P[i:i+250]=p.cpu(); M[i:i+250]=(v[...,0]-v[...,1]).cpu()
    if i==5000: print('eta s',(time.time()-t)*N/5250,flush=True)
np.savez_compressed(out,X=X.numpy().astype(np.int32),A=A,B=B,P=P,M=M)
tok=AutoTokenizer.from_pretrained('EleutherAI/pythia-14m'); x=X.numpy()
nxt=np.concatenate([x[:,1:],x[:,2:3]],1)
print('time',time.time()-t); print('p tok block  ok%  decisive%  minmargin  top wrong answers')
nm=['|','name','color','animal','place']
for p in range(L):
  ok=A[:,p]==nxt[:,p]; w=A[~ok,p]; u,c=np.unique(w,return_counts=True); o=np.argsort(-c)[:5]
  print(p,nm[p%5],p//5+1,round(100*ok.mean(),3),round(100*(P[:,p]>=.5).mean(),2),float(M[:,p].min()),[(tok.decode([int(u[j])]),int(c[j])) for j in o],'distinct wrong',len(u),'wrong&dec',int((~ok&(P[:,p]>=.5)).sum()))

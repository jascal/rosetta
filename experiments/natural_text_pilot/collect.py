"""Pilot references: pythia-160m greedy answers on 128-token wikitext-103 windows. usage: collect.py OUT.npz (GPU, 90 s)"""
import torch,numpy as np,time,sys
from datasets import load_dataset
from transformers import AutoTokenizer,AutoModelForCausalLM
L=128; tok=AutoTokenizer.from_pretrained('EleutherAI/pythia-160m'); m=AutoModelForCausalLM.from_pretrained('EleutherAI/pythia-160m',dtype=torch.float32).cuda().eval()
def rows(split,n):
  ds=load_dataset('Salesforce/wikitext','wikitext-103-raw-v1',split=split); buf=[];i=0
  while len(buf)<n*L and i<len(ds): buf+=tok('\n'.join(ds[i:i+2000]['text']))['input_ids']; i+=2000
  k=min(n,len(buf)//L); return np.array(buf[:k*L],np.int32).reshape(k,L)
def ref(X,budget):
  out=[];t=time.time()
  with torch.no_grad():
    for i in range(0,len(X),64):
      if time.time()-t>budget: break
      out.append(m(torch.from_numpy(X[i:i+64]).long().cuda()).logits.argmax(-1).cpu().numpy().astype(np.int32))
  A=np.concatenate(out); print('contexts',A.size,'sec',round(time.time()-t,1),flush=True); return X[:len(A)],A
T,TA=ref(rows('train',24000),70); V,VA=ref(rows('validation',2400),20); np.savez(sys.argv[1],T=T,TA=TA,V=V,VA=VA)

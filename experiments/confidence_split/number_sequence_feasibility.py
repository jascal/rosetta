"""Feasibility for the number-sequence task: how often each host is confident. Never reads or prints an answer."""
import torch,itertools
from transformers import AutoModelForCausalLM,AutoTokenizer
tk=AutoTokenizer.from_pretrained('EleutherAI/pythia-160m')
def ids(s): return tk(s)['input_ids']
single=[n for n in range(0,1000) if len(ids(f' {n}'))==1];print('single-token numbers',len(single),'max contiguous from 0:',next((i for i in range(1000) if i not in set(single)),1000))
S=set(single)
def prog(sep,k,steps): 
  out={}
  for s in steps:
    q=[ids(sep.join(f' {a+i*s}' for i in range(k))+sep) for a in range(0,1000) if all(a+i*s in S and a+i*s>=0 for i in range(k+1))]
    n=max(set(map(len,q)),key=list(map(len,q)).count);out[s]=[x for x in q if len(x)==n]
  return out
for name in('pythia-160m','pythia-410m','pythia-1.4b','pythia-2.8b'):
  try: m=AutoModelForCausalLM.from_pretrained('EleutherAI/'+name,dtype=torch.float32 if name!='pythia-2.8b' else torch.float16,local_files_only=True).cuda().eval()
  except Exception as e: print(name,'unavailable',type(e).__name__);continue
  for k in(4,6):
    r=[]
    for s,q in prog(',',k,(1,2,3,5,10,-1)).items():
      c=0
      with torch.no_grad():
        for i in range(0,len(q),128): c+=(m(torch.tensor(q[i:i+128]).cuda(),logits_to_keep=1).logits[:,-1].float().softmax(-1).max(-1)[0]>=.5).sum().item()
      r.append(f'step {s}: {c/len(q):.2f} of {len(q)}')
    print(name,'terms',k,r,flush=True)
  del m;torch.cuda.empty_cache()

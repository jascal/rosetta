"""Host answers and top probabilities on wikitext validation. usage: collect.py DATA_DIR OUT.npz (GPU)"""
import torch,numpy as np,sys
from transformers import AutoModelForCausalLM
x=np.load(sys.argv[1]+'/validation_tokens.npz')['x'];m=AutoModelForCausalLM.from_pretrained('EleutherAI/pythia-160m',dtype=torch.float32).cuda().eval();P=[];A=[]
with torch.no_grad():
  for i in range(0,len(x),64):
    p,a=m(torch.from_numpy(x[i:i+64]).long().cuda()).logits.softmax(-1).max(-1);P.append(p.cpu().numpy());A.append(a.cpu().numpy())
np.savez(sys.argv[2],P=np.concatenate(P),A=np.concatenate(A))

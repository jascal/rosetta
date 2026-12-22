"""Ten more random-weight controls per architecture. usage, from the repo root: more_controls.py WEIGHTS_DIR OUT_DIR"""
import sys,numpy as np,torch,itertools
sys.path.insert(0,'py'); import collect_planted_host as C
W,OUT=sys.argv[1:]
for c in (15,18,19,25,26,36):
  k,n,causal,bos,first=C.CASES[c];sh={a:b.shape for a,b in torch.load(W+f'/{c}.pth',weights_only=True,map_location='cpu').items() if b.is_floating_point()}
  x=np.load(f'reference/benchmarks/interpbench_planted/case{c}.npz')['x'];ids=torch.cat([torch.full((len(x),1),bos),torch.from_numpy(x.astype(np.int64))+first],1).cuda()
  for seed in range(1000,1010):
    g=torch.Generator().manual_seed(seed);w={a:torch.randn(s,dtype=torch.float64,generator=g).cuda() for a,s in sh.items()}
    with torch.no_grad(): r=[C.forward(w,ids[i:i+2000],causal)[:,1:].softmax(-1).max(-1) for i in range(0,len(ids),2000)]
    np.savez(OUT+f'/c{c}_{seed}.npz',x=x,answer=torch.cat([q[1] for q in r]).cpu().numpy(),prob=torch.cat([q[0] for q in r]).cpu().numpy(),symbols=k,all_inputs=False)

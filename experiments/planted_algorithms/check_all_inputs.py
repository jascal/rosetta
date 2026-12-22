"""Cases 18 and 19 on every input, in Python (not Datalog). usage, from the repo root: check_all_inputs.py WEIGHTS_DIR"""
import sys,json,torch,numpy as np,time
sys.path.insert(0,'py'); from collect_planted_host import CASES,forward
O='reference/benchmarks/interpbench_planted/';S=sys.argv[1]+'/'
for c in (18,19):
  k,n,causal,bos,first=CASES[c];w={a:b.double().cuda() for a,b in torch.load(S+f'{c}.pth',weights_only=True,map_location='cpu').items() if b.is_floating_point()}
  t=json.load(open(O+f'case{c}.json'))['table'];dim=12;T=torch.full((dim,dim),-1).cuda()
  for r in t: (T.__setitem__((r[0]+1,0),r[1]) if c==18 else T.__setitem__((r[0]+1,r[1]+1),r[2]))
  tot=k**n;pw=torch.tensor([k**(n-1-i) for i in range(n)]).cuda();miss=unc=low=seen=0;t0=time.time()
  with torch.no_grad():
    for s in range(0,tot,20000):
      x=torch.arange(s,min(tot,s+20000)).cuda()[:,None]//pw%k
      p,a=forward(w,torch.cat([torch.full((len(x),1),bos).cuda(),x+first],1),causal)[:,1:].softmax(-1).max(-1)
      if c==18: g=T[(x[:,:,None]==x[:,None]).sum(2)+1,0]
      else: g=T[torch.cat([torch.full((len(x),1),-1).cuda(),x[:,:-1]],1)+1,x+1]
      sure=p>=.5;seen+=sure.sum().item();low+=(~sure).sum().item();unc+=(sure&(g<0)).sum().item();miss+=(sure&(g>=0)&(g!=a)).sum().item()
      if time.time()-t0>120: print('stopped at',s,'of',tot);break
  print('case',c,'sequences',tot,'confident contexts',seen,'not confident',low,'mismatches',miss,'undecided',unc,round(time.time()-t0),'s',flush=True)

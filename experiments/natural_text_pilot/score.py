"""Pilot coverage and agreement of n-gram and copy rules. Exploratory, validation split only. usage: score.py REFS.npz"""
import numpy as np,sys
z=np.load(sys.argv[1]);T,TA,V,VA=z['T'],z['TA'],z['V'],z['VA'];L=128
def keys(X,k):
  h=np.zeros(X.shape,np.uint64)
  for j in range(k):
    s=np.zeros_like(h); s[:,j:]=X[:,:L-j].astype(np.uint64)+1; h=h*np.uint64(1000003*2654435761%2**61|1)+s
  return h
def table(k,frac=1.):
  n=int(len(T)*frac);h=keys(T[:n],k)[:,k-1:].ravel();a=TA[:n,k-1:].ravel();o=np.lexsort((a,h));h,a=h[o],a[o]
  new=np.r_[True,(h[1:]!=h[:-1])|(a[1:]!=a[:-1])];i=np.flatnonzero(new);c=np.diff(np.r_[i,len(h)]);kh,ka=h[i],a[i]
  g=np.flatnonzero(np.r_[True,kh[1:]!=kh[:-1]]);sup=np.add.reduceat(c,g);gid=np.repeat(np.arange(len(g)),np.diff(np.r_[g,len(kh)]))
  o=np.lexsort((-c,gid));f=o[np.flatnonzero(np.r_[True,gid[o][1:]!=gid[o][:-1]])];return kh[g],ka[f],sup,c[f]/sup
def ev(frac,s,d,K=5,copy=None):
  pred=np.full(V.shape,-1);nr=0
  for k in range(1,K+1):
    u,a,sup,det=TB[frac][k];ok=(sup>=s)&(det>=d);u2,a2=u[ok],a[ok];nr+=len(u2)
    if not len(u2): continue
    h=keys(V,k);p=np.minimum(np.searchsorted(u2,h),len(u2)-1);hit=u2[p]==h;hit[:,:k-1]=False;pred[hit]=a2[p][hit]
  return pred,nr
def copyrule(minlen,minsup):
  pred=np.full(V.shape,-1)
  for r in range(len(V)):
    x=V[r];eq=x[:,None]==x[None];ml=np.zeros((L+1,L+1),int)
    for i in range(1,L+1): ml[i,1:]=(ml[i-1,:-1]+1)*eq[i-1]
    ml=ml[1:,1:];M=(ml>=minlen)&np.tri(L,L,-1,bool)
    for i in np.flatnonzero(M.any(1)):
      s=x[np.flatnonzero(M[i])+1]
      if len(s)>=minsup and (s==s[0]).all(): pred[r,i]=s[0]
  return pred
def show(n,p,extra=''): f=p>=0;print(f'{n:44s} cov {100*f.mean():6.2f}%  agree {100*(p==VA)[f].mean():6.2f}%  wrong {int((f&(p!=VA)).sum())} of {int(f.sum())} {extra}',flush=True)
TB={f:{k:table(k,f) for k in range(1,6)} for f in(.1,1.)}
for s,d in((1,0),(3,.8),(3,1),(5,1),(10,.95),(10,1),(30,.99),(30,1)): p,n=ev(1.,s,d);show(f"ngram sup>={s} det>={d}",p,f"rules {n}")
for q in((3,.8),(10,.95),(10,1)): p,n=ev(.1,*q);show(f"  10% of train, sup,det {q}",p,f"rules {n}")
b,_=ev(1.,10,1)
for l,q in((2,1),(3,1),(5,1),(8,1),(3,2)):
  c=copyrule(l,q);show(f'copy match>={l} sources>={q}',c);show('   only where ngram(10,1) abstains',np.where(b<0,c,-1))
print('--- combined: copy(8,1) first, then ngram')
c=copyrule(8,1)
for q in((3,.8),(10,.95)):
  p,n=ev(1.,*q);show(f'copy(8,1) + ngram{q}',np.where(c>=0,c,p),f'rules {n}+1')
g=c>=0;print('windows with any copy(8) firing',round(g.any(1).mean(),3),'share of firings in top 5% windows',round(np.sort(g.sum(1))[-len(V)//20:].sum()/g.sum(),3))

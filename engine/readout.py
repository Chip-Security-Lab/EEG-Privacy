from core import *
import joint as jj
def center(x):return x-x.mean(-1,keepdims=True)
def logmap(p,cfg):return center(np.log((abs(p)**2/cfg.m[None,...,13:30]).clip(1e-20)).mean((2,3)))
def powervec(p,cfg):
 return center(np.log((2*np.square(abs(p)).sum((2,3))).clip(1.e-13)))-cfg.mean
def top(x,cfg):
 g=center(cfg.center-cfg.mean)
 return (x@(g/np.linalg.norm(g,axis=1,keepdims=True)).T).argmax(1)

supp=['指定频带动作查表','五带统一动作查表','抵消估计增益后β能量查表','抵消估计增益后β模板查表','不变量正向查表','不变量反向查表']
def readout(y,cfg):
 z=jj.spec(y.astype('f8'));G=cfg.center-cfg.mean
 D=center(G);D/=np.linalg.norm(D,axis=1,keepdims=True)
 a=[]
 for l,u in BANDS:
  w=center(np.log((abs(z[...,l:u])**2/cfg.m[None,...,l:u]).clip(1.e-20)).mean((2,3)))
  a.append(3*(u-l)*np.maximum(0,w@D.T)**2)
 f=np.stack(a,1)
 k=jj.encode(jj.beta(jj.spec(y)),cfg)
 p=z[...,13:30];h=logmap(p,cfg);b=powervec(p,cfg)
 q=p*np.exp(-.5*G[k])[:,:,None,None]
 z[...,13:30]=q
 lab=jj.encode(jj.beta(z),cfg);v=logmap(q,cfg)
 return np.column_stack([k,f[:,3].argmax(1),f.sum(1).argmax(1),lab,np.maximum(0,v@D.T).argmax(1),top(h-b,cfg),top(b-h,cfg)]),h,b


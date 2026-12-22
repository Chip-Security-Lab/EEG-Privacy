from pathlib import Path
import os, csv, sys,time, numpy as np
from scipy import fft
from scipy.special import softmax
from sklearn.cluster import KMeans
from types import SimpleNamespace as NS
from functools import lru_cache
home=Path(__file__).resolve().parent
from core import work as runroot,meta
bands=[(1,4),(4,8),(8,13),(13,30),(30,46),(46,125)]
def db(d,r,j):
 w=np.load(runroot/'intermediate'/d/f'v{r}_{j}.npy',mmap_mode='r')
 a=meta(d,j)
 if j:
  keep=a.run>=3
  a=NS(**{k:v[keep]for k,v in vars(a).items()})
  a.run=np.array([0,0,0,1,2,4,5])[a.run]
  w=w[keep]
 return w,a
def spec(w):return fft.rfft(w.reshape(len(w),-1,3,250),axis=-1,norm='ortho')
def inv(z):return np.ascontiguousarray(fft.irfft(z,n=250,axis=-1,norm='ortho').reshape(len(z),-1,750),dtype=np.float32)
def norm(x):return np.linalg.norm(x.reshape(len(x),-1),axis=1).clip(1e-10)
def unit(x,ax=-1):return x/np.linalg.norm(x,axis=ax,keepdims=True).clip(1e-10)
def bdata(w):
 b=spec(w)[:,:,:,13:30].copy()
 x=2*np.sum(abs(b)**2,axis=-1)
 t=np.log(x.sum(-1).clip(1e-9));t-=t.mean(1,keepdims=True)
 return b,x,t
def model(x,half):
 b,p,t=bdata(x);km=KMeans(4,n_init=10,random_state=304).fit(t)
 sig=np.log(p.clip(1e-9));sig-=sig.mean(1,keepdims=True)
 def means(h):
  return np.stack([sig[h&(km.labels_==k)].mean(0)for k in range(4)])
 a,r=means(half),means(~half)
 a-=a.mean(0);r-=r.mean(0)
 M=np.sign(a+r)*np.sqrt((a*r).clip(0));M-=M.mean(1,keepdims=True)
 return NS(km=km,M=M)
def get(w,c,mode,cap=.095):
 b,p,t=bdata(w)
 dist=c.km.transform(t)
 prob=softmax(-dist**2/1.7,axis=1)
 if mode=='diag':
  z=np.einsum('nk,kct->nct',prob,c.M)
  aim=b*np.exp(.5*z[...,None]);aim*= (norm(b)/norm(aim))[:,None,None,None]
  dif=aim-b
 else:
  v=c.M
  if mode=='sparse':
   v=v*np.where(v>np.quantile(v,.8,axis=1,keepdims=True),1.,0.)
  if mode=='fixed':v=v.mean(2,keepdims=True)*np.ones_like(v)
  u=unit(v,1).astype('f4')
  pr=np.einsum('kct,nctf->nktf',u,b)
  dif=np.einsum('kct,nktf,nk->nctf',u,pr,prob)
 adj=dif* (cap*norm(w)/norm(dif)/np.sqrt(2))[:,None,None,None]
 zz=spec(w);zz[...,13:30]+=adj
 return inv(zz)

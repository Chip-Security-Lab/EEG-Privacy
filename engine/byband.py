"""Independent per-band and leave-one-band-out phase audit on each final waveform."""
from joint import *
here=work
from legacy import split
from probes import scores
def stack(x):
 C=x.shape[1];I,J=np.triu_indices(C,1)
 out=np.empty((len(x),6,C*(C-1)),dtype='f4')
 for pos in range(0,len(x),96):
  z=spec(x[pos:pos+96]);n=len(z)
  for k,(l,h) in enumerate(bands):
   u=z[...,l:h].reshape(n,C,-1);u=u/abs(u).clip(1e-12)
   r=(u@u.conj().swapaxes(1,2))[:,I,J]/u.shape[2]
   out[pos:pos+n,k]=np.hstack((r.real,r.imag))
 return out
def check(d,r,arm):
 loc=here/arm;fn=loc/f'band_{d}_{r}.npz'
 if fn.exists():return

 l=[db(d,r,i)[1]for i in [0,1]]
 S=[a.s for a in l];R=[a.run for a in l]
 F=[stack(np.load(work/'waveforms'/f'{d}_{r}_{j}.npy',mmap_mode='r'))for j in [0,1]]
 pack={}
 for md,i,tr,te in split(S,R):
  # Standardize on registration only. Equal electrode-edge weight for each one-band score.
  V=[]
  for k in range(6):
   X=F[i][tr,k];Z=F[1][te,k]
   m=X.mean(0);u=X.std(0).clip(1.e-9)
   A=np.eye(9)[S[i][tr]].T;A/=A.sum(1,keepdims=True)
   U=A@((X-m)/u)
   V.append(((Z-m)/u)@U.T-.5*(U*U).sum(1))
  G=sum(V);pc=np.stack([v.argmax(1)for v in V+[G]+[G-u for u in V]]).astype('u1')
  pack[md]=pc
  if md=='later':stamp(arm,d,r,np.round((pc==S[1][te]).mean(1)[:7],3))
 np.savez_compressed(fn,**pack)

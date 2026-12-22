"""Joint and second-harmonic tests. No query identity/action enters the attacker fitting."""
from joint import *
here=work
from legacy import split
def source(x):
 C=x.shape[1];I,J=np.triu_indices(C,1);features=[]
 for pos in range(0,len(x),96):
  z=spec(x[pos:pos+96]);n=len(z)
  e=np.log((abs(z[...,13:30])**2).sum(3).clip(1e-15))
  E=np.log(np.exp(e).sum(2))
  B=np.c_[E-E.mean(1,keepdims=True),e.reshape(n,-1)]
  P=[];H=[]
  for l,h in bands:
   u=z[...,l:h].reshape(n,C,-1);u=u/abs(u).clip(1e-12)
   for G,k in [(P,u),(H,u*u)]:
    r=(k@k.conj().swapaxes(1,2))[:,I,J]/k.shape[2]
    G.extend((r.real,r.imag))
  features.append((B,np.hstack(P),np.hstack(H)))
 return [np.vstack(v).astype('f4')for v in zip(*features)]
def gram(x,z):
 a=x.mean(0);b=x.std(0).clip(1e-8)
 x=(x-a)/b;z=(z-a)/b
 out=np.zeros((len(z),len(x)),dtype='f4')
 for j in range(0,x.shape[1],512):
  out+=z[:,j:j+512]@x[:,j:j+512].T
 out*=-2;out+=np.square(z).sum(1)[:,None];out+=np.square(x).sum(1)[None,:]
 return np.exp(-.5*out/x.shape[1])
def diag(G,A,B,y,t):
 # The following aggregation is diagnostic only, complete labels after predictions.
 def Q(s,y):
  u=np.eye(36)[4*s+y];assert u.sum(0).min()>0
  w=(u/u.sum(0)).reshape(len(u),9,4)
  return (w-w.mean(1,keepdims=True)).reshape(len(u),36)
 v=Q(A,y);w=Q(B,t)
 return (w*(G@v)).sum()/36
def evaluate(d,r,arm):
 loc=here/arm

 rec=np.load(loc/f'joint_{d}_{r}.npz')
 L=[db(d,r,j)[1]for j in range(2)];ids=[a.s for a in L];runs=[a.run for a in L]
 F=[source(np.load(work/'waveforms'/f'{d}_{r}_{j}.npy',mmap_mode='r'))for j in [0,1]]
 result={}
 for md,i,tr,te in split(ids,runs):
  s=ids[i][tr];truth=ids[1][te]
  B,P,H=[gram(F[i][j][tr],F[1][j][te])for j in range(3)]
  mats={'β核':B,'相位核':P,'二倍角核':H,'β×相位':B*P,'相位×二倍角':P*H,'β×相位×二倍角':B*P*H}
  if md=='later':
   for sd in (3801,3802,3803):
    p=rec['task'+str(sd)]
    mats['β×相位×动作'+str(sd)]=B*P*(.1+.9*(p[te,None]==p[None,tr]))
  pred=[];score=[]
  Y=np.eye(9)[s];Y=Y/Y.sum(0)
  for key,M in mats.items():
   pred.append((M@Y).argmax(1).astype('u1'))
   score.append(diag(M,s,truth,L[i].y[tr],L[1].y[te]))
  result[md]=np.stack(pred);result[md+'name']=np.array(list(mats));result[md+'delta']=np.array(score)
  stamp(arm,d,r,md,np.round(np.mean(np.stack(pred)==truth,axis=1),3))
 np.savez_compressed(loc/f'extra_{d}_{r}.npz',**result)

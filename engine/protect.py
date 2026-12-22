"""V99: extend V98 release, no held-out fitting. Train/test phase updates are trial-local."""
from common import *
os.environ["CUBLAS_WORKSPACE_CONFIG"]=":4096:8"
import torch
bands=[(1,4),(4,8),(8,13),(13,30),(30,46),(46,125)]
def field(b,i):
 # trials x electrodes x frequency-window bins
 c=b.shape[1];I,J=np.triu_indices(c,1)
 u=b/np.maximum(abs(b),1e-12);h=u.mean(2)
 pairs=[u]
 if i<2:pairs.append(unit(b,2)*np.sqrt(b.shape[2]))
 out=[]
 for U in pairs:
  e=(U@U.conj().transpose(0,2,1))[:,I,J]/U.shape[2]
  out.extend([e.real,e.imag])
 return np.column_stack([*out,h.real,h.imag])
def getf(b,i):return np.vstack([field(b[j:j+96],i).astype('f4') for j in range(0,len(b),96)])
def cells(v,s,y):
 A=np.eye(36)[s*4+y].T
 assert A.sum(1).min()>0
 return ((A/A.sum(1,keepdims=True))@v).reshape(9,4,-1)
def tasknode(F,a,i,C):
 m=F.mean(0,dtype='f8');sd=F.std(0,dtype='f8').clip(1e-5)
 z=((F-m)/sd).astype('f4')
 t=cells(z,a.s,a.y).mean(0)
 Q=np.linalg.svd(t-t.mean(0),full_matrices=False)[2][:3]
 I,J=np.triu_indices(C,1);Id=np.eye(C);S=Id[I]+Id[J];D=(Id[I]-Id[J])[:,:-1]
 B=np.block([[S,np.zeros_like(D)],[np.zeros_like(S),D]])
 E=np.vstack([B]*(1+(i<2))+[np.zeros((2*C,2*C-1))])
 U=np.linalg.qr(E-Q.T@(Q@E),mode='reduced')[0]
 assert abs(Q@U).max()<1e-6
 return m,sd,Q,U,z
def components(X,a,i,C):
 m,sd,Q,U,z=tasknode(X,a,i,C)
 # two splits within the training recording. Contrast balanced by action.
 def contrast(g):
  v=cells(z[g],a.s[g],a.y[g]);v-=v.mean(0)
  s=v.mean(1)
  return np.vstack([s/3,(v-s[:,None]).reshape(36,-1)/12])
 def rem(x):return x-(x@Q.T)@Q-(x@U)@U.T
 A,B=[rem(contrast(mask))for mask in (a.run<=3,a.run>3)]
 # low-rank spectral decomposition of (A.T B + B.T A) / 2
 q,r=np.linalg.qr(np.hstack([A.T,B.T]),mode='reduced')
 x,y=np.hsplit(r,2)
 lam,v=np.linalg.eigh((x@y.T+y@x.T)*.5)
 sel=np.where(lam>1e-7)[0][::-1][:8]
 L=(q@v[:,sel]).T
 assert len(L)>0 and abs(L@Q.T).max()<1e-6 and abs(L@U).max()<1e-6
 return NS(m=m,s=sd,Q=Q,U=U,L=L,lam=lam[sel])

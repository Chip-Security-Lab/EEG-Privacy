from core import *
from scipy.optimize import linear_sum_assignment,linprog
from sklearn.cluster import KMeans
from common import norm,db,bands
def beta(z):
 p=2*np.sum(abs(z[...,13:30])**2,axis=(2,3),dtype='f8')
 b=np.log(p.clip(1e-13));return b-b.mean(1,keepdims=True)
def blockrates(labels,t):
 s=labels.s;y=labels.y
 for keep in [s>=0,labels.run<=3,labels.run>3]:
  n=np.bincount(16*s[keep].astype(int)+4*y[keep]+t[keep],minlength=144).reshape(9,4,4).astype(float)
  assert n.sum(2).min()>0
  yield (n.sum(1)/n.sum((1,2))[:,None],n/n.sum(2,keepdims=True))
def fit_kernel(labels,t):
 # Unknown true action for new trials. One shared 4x4 stochastic correction for all identities.
 # Each block has four auxiliary upper envelopes. Minimize conditional risk before later waveform checks.
 blocks=list(blockrates(labels,t));dim=16+4*len(blocks)
 def expr(u,j):
  q=np.zeros(dim);q[j:16:4]=u;return q
 I=np.eye(4);L=[];R=[]
 for k,(F,T) in enumerate(blocks):
  ids=np.arange(16+4*k,20+4*k)
  for j in range(4):
   for p in F:
    x=expr(p,j);x[ids[j]]-=1;L.append(x);R.append(0.)
   for ty in T.transpose(1,0,2):
    for p in ty:
     for q in ty:
      if np.array_equal(p,q):continue
      L.append(expr(p-q,j));R.append(.08)
  u=np.zeros(dim);u[ids]=1;L.append(u);R.append(1.10)
 P=np.stack([I[t[labels.y==j]].mean(0)for j in range(4)]) # true classes x initial actions
 obj=np.zeros(dim);obj[:16]=-((P.T+.02*I)/4).reshape(-1)
 eq=[sum(expr(p,j)for j in range(4))for p in I]+[expr(np.ones(4),j)for j in range(3)]
 ans=linprog(obj,A_ub=L,b_ub=R,A_eq=eq,b_eq=np.ones(len(eq)),bounds=(0,1),method='highs')
 assert ans.success,ans.message
 K=ans.x[:16].reshape(4,4).clip(0,1);K/=K.sum(1,keepdims=True)
 def stats(H):
  return np.array([[(F@H).max(0).sum(),np.max(np.ptp(T@H,axis=0)),np.trace(T.mean(0)@H)/4] for F,T in blocks])
 post=stats(K);assert post[:,0].max()<1.100001 and post[:,1].max()<.080001
 return K,stats(I),post
def fit(x,l):
 B=[];M=np.zeros((x.shape[1],3,126),'f8')
 for i in range(0,len(x),96):
  z=spec(x[i:i+96]);B.append(beta(z));M+=np.sum(abs(z)**2,axis=0,dtype='f8')
 m=(M/len(x)).clip(1e-12).astype('f4');B=np.vstack(B)
 cl=KMeans(n_clusters=4,n_init=12,random_state=4181).fit(B)
 f=np.bincount(cl.labels_*4+l.y,minlength=16).reshape(4,4)
 idx=linear_sum_assignment(-f)[1]
 cent=cl.cluster_centers_[np.argsort(idx)];t=idx[cl.labels_]
 K,pre,post=fit_kernel(l,t)
 # public log energy patterns are centered over electrodes; no individual templates
 return NS(K=K,pre=pre,post=post,center=cent,m=m,mean=B.mean(0))
def encode(b,c):
 return (2*b@c.center.T-np.sum(c.center**2,axis=1)).argmax(1)
def plan(x,c,g):
 z=spec(x);b=beta(z);t=encode(b,c)
 u=g.random(len(x));j=(c.K[t].cumsum(1)<u[:,None]).sum(1).clip(0,3)
 return z,b,t,j
def strong(x,c,rng):
 # Stress diagnostic: unbounded relative to V98. Retains the trial's spectrum at low log gain.
 z,b,t,j=plan(x,c,rng[0]);n,C=x.shape[:2]
 A=abs(z)
 H=-np.log(rng[1].random(z.shape,dtype='f4').clip(1e-7))
 target=c.m*(np.maximum(A*A/c.m,1e-12)**.05)*H**.95
 target[...,13:30]*=np.exp(c.center[j]-c.mean)[:,:,None,None]
 z*=np.sqrt(target/(A*A).clip(1e-24))
 U=rng[2].random(z.shape,dtype='f4')
 theta=(U[...,1:125]-.5)*(2*np.pi)
 z[...,1:125]*=np.cos(theta)+1j*np.sin(theta)
 z[...,::125]*=np.where(U[...,::125]<.5,-1,1)
 y=inv(z)
 return y,t,j,np.ones(n),np.zeros(n),encode(beta(spec(y)),c)
def release(x,c,d,r,k,arm):
 seq=np.random.SeedSequence([1018741,*d.encode(),r,k])
 rng=[np.random.default_rng(u)for u in seq.spawn(3)]
 assert arm=='stress'
 fn=strong
 y=np.empty_like(x);stats=[]
 for i in range(0,len(x),64):
  w,*u=fn(x[i:i+64],c,rng);y[i:i+len(w)]=w;stats.append(np.column_stack(u))
 dist=norm(y-x)/norm(x)
 assert np.isfinite(y).all()and (arm=='stress'or max(dist)<.10)
 return y,np.column_stack((np.vstack(stats),dist))


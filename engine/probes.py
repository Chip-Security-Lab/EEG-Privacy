from common import *
work=runroot/'waveforms'
here=runroot/'attacks'
import legacy
legacy.work=work
from common import model,get,bdata
from legacy import split,inputs
from protect import field,getf,components,bands
from scipy.spatial.distance import cdist
from scipy.special import logsumexp
import gc
def scores(x,z,s):
 m=x.mean(0);sd=x.std(0).clip(1e-9)
 X=(x-m)/sd;Z=(z-m)/sd;U=np.eye(9)[s].T;U/=U.sum(1,keepdims=True)
 M=U@X;v=.4*(U@(X*X)-M*M)+.6
 return np.stack([Z@M.T-.5*(M**2).sum(1),Z@(M/v).T-.5*(Z*Z)@(1/v).T-.5*((M*M/v)+np.log(v)).sum(1)])
def kde(a,z,s):
 mu=a.mean(0);sd=a.std(0).clip(1e-9)
 x=(a-mu)/sd;b=(z-mu)/sd
 d=(np.sum(x*x,1)[None,:]+np.sum(b*b,1)[:,None]-2*b@x.T)/a.shape[1]
 return np.column_stack([logsumexp(-3*d[:,s==i],axis=1)-np.log(sum(s==i))for i in range(9)]).argmax(1)
def trialF(w,band):
 l,h=bands[band]
 def part(q):
  z=spec(q)[...,l:h].reshape(len(q),q.shape[1],-1)
  return field(z,band).astype('f4')
 return np.vstack([part(w[it:it+96])for it in range(0,len(w),96)])
def muId(x,l):
 u=np.eye(36)[l.s*4+l.y].T;u/=u.sum(1,keepdims=True);v=(u@x).reshape(9,4,-1).mean(1)
 return v-v.mean(0)
def diagnose(d,r):
 Z,L=inputs(d,r)
 X=[db(d,r,i)[0] for i in [0,1]]
 a,b=L;C=X[0].shape[1]
 ids=[a.s,b.s];runs=[a.run,b.run];splits=list(split(ids,runs))
 task=model(X[0],a.run<=3)
 onlybeta=[get(x,task,'sparse',.093)for x in X]
 rec=[];diag=[];answers={}
 def add(v,mode,name,p,g):
  if v=='V100':answers[(mode,name)]=p.astype('u1')
 for ver,ws in [('V100',Z)]:
  # V98-cluster alignments held fixed for probing the residual task code
  V=[];M=[];H=[];D=[]
  for x in ws:
   B,E,T=bdata(x)
   W=task.km.transform(T)
   p=W.argmin(1);m=np.eye(4)[p]
   U=unit(task.km.cluster_centers_)
   rho=(T*U[p]).sum(1,keepdims=True)
   z=T-rho*U[p]
   V.append(p);M.append(np.c_[m,rho]);H.append(np.c_[m,rho,z]);D.append(T)
  for mode,i,tr,te in splits:
   s=ids[i][tr];g=b.s[te]
   cc=np.bincount(4*s+V[i][tr],minlength=36).reshape(9,4)+1
   add(ver,mode,'首选簇查表',(cc/cc.sum(1,keepdims=True)).argmax(0)[V[1][te]],g)
   for lab,src in zip(['首选簇与强度','首选簇强度及余量','相对能量核密度'],[M,H,D]):
    add(ver,mode,lab,kde(src[i][tr],src[1][te],s),g)
 bundle={}
 perm=np.stack([np.random.default_rng(j).permutation(9)for j in range(999)])
 def comp(zz,c,loc):
  ZZ=(zz-c.m.astype('f4'))/c.s.astype('f4')
  A=ZZ@c.Q.T.astype('f4');B=ZZ@c.U.astype('f4')
  R=ZZ-A@c.Q.astype('f4')-B@c.U.T.astype('f4')
  return A,B,R,ZZ,R@c.L.T.astype('f4')
 for band in range(6):
  bo=[trialF(x,band)for x in onlybeta]
  cfg=components(bo[0],a,band,C)
  ref=comp(bo[1],cfg,1)
  for ver,ws in [('V100',Z)]:
   ft=bo if band!=3 and ver=='V98' else [trialF(x,band)for x in ws]
   pair=[comp(q,cfg,j)for j,q in enumerate(ft)]
   # held data used here solely for independent diagnostics
   S,T=[muId(w[2],l)for w,l in zip(pair,L)]
   G=S@T.T
   per=G[np.arange(9)[None],perm].sum(1)
   obs=np.trace(G);cos=obs/(np.linalg.norm(S)*np.linalg.norm(T)+1e-12)
   test=pair[1]
   diag.append(dict(version=ver,band=band,crosscos=cos,trace=obs,permP=(1+sum(per>=obs))/1000.,axis98=float(np.mean(ref[4]**2)),axis99=float(np.mean(test[4]**2)),taskShift=float(np.sum((test[0]-ref[0])**2)/np.sum(ref[0]**2))))
   for mode,i,tr,te in splits:
    s=ids[i][tr];g=b.s[te]
    for j,nm in enumerate(['公共任务','空间偏移','其他余量','全场','新增身份轴']):
     v=scores(pair[i][j][tr],pair[1][j][te],s)
     for cat in ['低频'if band<2 else '其余相位','联合']:
      key=(ver,mode,cat,nm)
      if key in bundle:bundle[key]+=v
      else:bundle[key]=v.copy()
   del pair,ft,test
  del ref,bo,cfg
 for (ver,mode,cat,nm),v in bundle.items():
  g=b.s if mode=='cross'else b.s[b.run>3]
  for j,n in enumerate(['均值','对角高斯']):
   lab='相位场 '+cat+' '+n+' '+nm
   add(ver,mode,lab,v[j].argmax(1),g)
   add(ver,mode,'反向'+lab,v[j].argmin(1),g)
 labels=sorted(set(k for _,k in answers))
 assert len(labels)==64
 np.savez_compressed(here/f'prob_{d}_{r}.npz',labels=labels,**{md:np.stack([answers[md,k] for k in labels])for md in ['cross','later']})

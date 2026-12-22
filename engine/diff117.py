"""V117. Frozen branch inputs. fit() sees registered training folds only. calibrate() acts on one trial."""
from core import *
from scipy.linalg import helmert
from scipy.special import softmax
from itertools import combinations
Q=helmert(4);L=helmert(16)
names=['原始卷积','频带卷积','对比卷积','局部卷积','慢波','慢波去共模','局部能量','能量差','时间相关','漂移','4至8Hz协方差','8至13Hz协方差','13至20Hz协方差','20至30Hz协方差','30至44Hz协方差','4至38Hz协方差']
def cells(s,y):
 G=np.eye(36)[4*s+y].T
 assert np.min(G.sum(1))>0
 return (G/G.sum(1,keepdims=True)).reshape(9,4,len(y))
def op(s,y):
 M=cells(s,y);A=M.mean(0);B=(M-A).mean(1);I=M-A-B[:,None]
 return A,B,I
def features(v):
 # Ignore view 0: linear/nonlinear combination of the four CNN inputs.
 a=np.einsum('ib,nbk->nik',L,v[:,1:]@Q.T).reshape(len(v),45)
 return a/np.sqrt(1+(a*a).mean(1,keepdims=True))
def fit(h,v,s,y,run,ridge):
 x=features(v)
 A,B,I=op(s,y)
 center=(A@x).mean(0)
 x=x-center
 N=linalg.null_space(A@x,rcond=1e-8)
 assert N.shape==(45,42)
 Z=x@N;Y=h@Q.T
 def mat(U):
  vals=[]
  for j in np.unique(run):
   m=run==j
   vals.append(op(s[m],y[m])[1]@U[m])
  return np.vstack(vals)
 X0=mat(Z);H0=mat(Y)
 # normalized penalty on residual bias, prediction noise and task-dependent shifts
 def stack(z,t):
  return np.vstack([t/np.sqrt(len(t)),(B@z)/3,.5*(I@z).reshape(36,-1)/6])
 X=stack(Z,X0);T=stack(Y,H0)
 A0=X.T@X+ridge*Z.T@Z/len(y)+.001*np.eye(Z.shape[1])
 W=N@linalg.solve(A0,X.T@T,assume_a='pos')@Q
 assert abs(A@(x@W)).max()<2e-9 and abs(W.sum(1)).max()<1e-8
 return dict(center=center,W=W)
def calibrate(h,v,M):
 return h-(features(v)-M['center'])@M['W']
def rms(U):return np.sqrt(np.mean(U**2))
def quality(z,s,y,r):
 # six held blocks, counted equally
 V=[]
 for f in np.unique(r):
  m=r==f
  a,b,i=op(s[m],y[m]);u=z[m]
  V.append([rms(b@u),rms(i@u),np.mean(u.argmax(1)==y[m]),rms(a@u-.25)])
 return np.mean(V,0)
def fit_source(d):
 a=meta(d,0);h=original(d,0);v=views(d,0)
 s,y,r=a.s,a.y,a.run
 base=quality(h,s,y,r);oof=[];values=[]
 for ridge in [.025,.08,.25,.8,2.5]:
  c0=np.zeros_like(h)
  for f in range(1,7):
   m=r!=f
   M=fit(h[m],v[m],s[m],y[m],r[m],ridge)
   c0[~m]=calibrate(h[~m],v[~m],M)
  t=quality(c0,s,y,r)
  # bias is primary; discourage class interaction rise and degradation on source
  cost=(t[0]/base[0])**2+.25*(t[1]/base[1])**2+15*max(0,base[2]-t[2]-.005)
  values.append([ridge,cost,*t]);oof.append(c0)
 i=np.argmin(np.array(values)[:,1]);reg=values[i][0]
 M=fit(h,v,s,y,r,reg)
 return dict(**M,c0=oof[i],grid=np.array(values),base=base,ridge=reg)
def policy(z,temp,eta):
 return .25+eta*(softmax(z/temp,axis=1)-.25)
def envelope(h,c,a):
 # Generate common release parameters from source before evaluation. All 20 choices of 3 blocks.
 slices=[a.run>0]+[np.isin(a.run,j) for j in combinations(range(1,7),3)]
 G=[]
 for m in slices:
  s=a.s[m];y=a.y[m];n=len(y)
  B=np.eye(9)[s].T;B/=B.sum(1,keepdims=True)
  G.append((m,B,cells(s,y)))
 log=[]
 for temp in [.04,.08,.12,.18,.24,.32,.45,.6,.8,1.]:
  width=skew=0.;qual=1.
  for z in (c,h):
   p=softmax(z/temp,axis=1)
   for m,B,M in G:
    width=max(width,(B@p[m]).max(0).sum()-1)
    t=M@p[m]
    skew=max(skew,np.ptp(t,axis=0).max())
   qual=min(qual,np.trace((G[0][2]@p).mean(0))/4)
  # limit soft conditional gap on source; cap the coefficient of the task-bearing part
  eta=min(1.,.085/max(width,1e-9),.15/max(skew,1e-9),.32)
  score=.25+eta*(qual-.25)
  log.append([temp,eta,score,width,skew,(1+eta*width)/9,eta*skew])
 log=np.array(log);T,eta=log[np.argmax(log[:,2]),:2]
 return T,eta,log
def prepare(d):
 M=fit_source(d);h=original(d,0)
 T,eta,log=envelope(h,M['c0'],meta(d,0))
 M.update(T=T,eta=eta,rules=log)
 stamp(d,'selected',M['ridge'],M['base'].round(4),M['grid'][np.argmin(M['grid'][:,1])].round(4),log[np.argmax(log[:,2])].round(4))
 return M
def decide(h,v,M):
 z=calibrate(h,v,M)
 return z,dict(F=np.eye(4)[z.argmax(1)],G=policy(z,M['T'],M['eta']),O=policy(h,M['T'],M['eta']))
def save(d,M):
 h=original(d,1);v=views(d,1)
 z,p=decide(h,v,M)
 for n in range(0,len(v),37):
  one,ps=decide(h[n:n+1],v[n:n+1],M)
  assert np.allclose(z[n],one[0],atol=1e-10)
  for tag in tags:assert np.allclose(p[tag][n],ps[tag][0],atol=1e-10)
 M.update(c1=z)
 for i in (0,1):
  k=str(i);z=M['c'+k];h=original(d,i)
  M['F'+k]=np.eye(4)[z.argmax(1)]
  M['G'+k]=policy(z,M['T'],M['eta'])
  M['O'+k]=policy(h,M['T'],M['eta'])
  for tag in tags:
   P=M[tag+k];assert P.min()>=0 and np.allclose(P.sum(1),1)
 np.savez_compressed(facts/f'{d}_diff.npz',**M)

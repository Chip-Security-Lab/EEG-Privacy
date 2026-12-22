"""Joint common and differential nuisance estimation. Fits consume source folds only."""
from offset119 import *
def xraw(v):return (v@Q.T).reshape(len(v),48)
def split(x):
 C=np.repeat(x.reshape(-1,16,3).mean(1,keepdims=True),16,axis=1).reshape(x.shape)
 return C,x-C
def phi(v,mode):
 x=xraw(v)
 if not mode:return x
 a,b=np.triu_indices(16)
 return np.hstack([x,(v@v.transpose(0,2,1))[:,a,b]])
def stats(s,y,r):
 # The 4 class and 9 subject centering operators have equal person and action weights.
 O=np.stack([cells(s,y)*((r==j)[None,None,:]) for j in np.unique(r)])
 O/=O.sum(3,keepdims=True)
 A=O.mean((0,1))
 D=O.mean(2);D=D-D.mean(1,keepdims=True)
 return A,D
def est(v,s,y,r,mode,reg):
 A,D=stats(s,y,r);x=xraw(v);f=phi(v,mode)
 mu=(A@f).mean(0);sd=f.std(0).clip(.08)
 f=(f-mu)/sd
 U=linalg.null_space((Q@A)@f,rcond=1e-10)
 z=f@U;gr=D@x
 # Different time blocks on the two sides of every pairing.
 target=((gr.sum(0)-gr)/(len(gr)-1)).reshape(-1,48)
 b=(D@z).reshape(-1,z.shape[1])
 H=b.T@b/len(b)+reg*z.T@z/len(z)+.001*np.eye(z.shape[1])
 W=U@linalg.solve(H,b.T@target/len(b),assume_a='pos')
 assert abs(A@f@W).max()<1e-8
 return dict(mu=mu,sd=sd,W=W,mode=np.array(mode),reg=np.array(reg))
def estimate(v,q):
 f=phi(v,int(q['mode']))
 return (f-q['mu'])/q['sd']@q['W']
def shifts(x,alpha):
 c,d=split(x)
 def push(b):return np.einsum('nb,nbj->nj',alpha,b.reshape(len(x),16,3))@Q
 return push(c),push(d)
def correct(m,q):
 x=estimate(m['v'],q)
 a,b=shifts(x,m['alpha'])
 return tail(m['base']-q['c']*a-q['d']*b,m)-m['delta']
def trials(m,s,y,r):
 # Each validation fold is predicted by a separate fitted offset map.
 for mode in (0,1):
  for reg in (.01,.08,.48):
   X=np.zeros((len(s),48))
   for j in np.unique(r):
    u=r!=j;Q0=est(m['v'][u],s[u],y[u],r[u],mode,reg)
    X[~u]=estimate(m['v'][~u],Q0)
   a,b=shifts(X,m['alpha'])
   for c,k in [(1.,1.),(.5,.5),(.2,.2),(1.,.5),(.5,1.),(.5,.2),(.2,.5)]:
    new=tail(m['base']-a*c-b*k,m)-m['delta']
    yield mode,reg,c,k,new,X
def signals(s,y,r):
 blocks=[]
 for idx in (np.ones(len(y),bool),np.isin(r,np.unique(r)[:len(np.unique(r))//2]),np.isin(r,np.unique(r)[len(np.unique(r))//2:])):
  B=cells(s,y)*idx;blocks.append(B/B.sum(2,keepdims=True))
 return np.stack(blocks)
def metric(h,s,y,O):
 p=softmax(h/.085,axis=1);z=np.eye(4)[h.argmax(1)]
 M=O@p;avg=M.mean(2)
 e=M*(1-np.eye(4));e=e/e.sum(3,keepdims=True).clip(1e-10)
 hm=(O@z).mean(2)
 def bias(a):return np.mean((a-a.mean(1,keepdims=True))**2)
 return np.array([bias(avg),bias(hm),bias(e),bias(M),np.mean((avg.max(1).sum(1)-1)**2)])
def pick(m,s,y,r):
 h=m['h'];X=xraw(m['v']);O=signals(s,y,r)
 B=stats(s,y,r)[1].mean(0)
 stat0=metric(h,s,y,O).clip(1e-9)
 acc0=np.mean(h.argmax(1)==y)
 pred=[]
 for mode,reg,c,k,h2,xx in trials(m,s,y,r):
  st=metric(h2,s,y,O)/stat0
  R=distances(h2,O,h);acc=np.mean(h2.argmax(1)==y)
  def ratio(a,b):return ((B@a-B@b)**2).sum()/((B@a)**2).sum()
  cn,dn=split(xx);cx,dx=split(X)
  cs,ds=ratio(cx,c*cn),ratio(dx,k*dn)
  # Nonzero treatment arm, subject to explicit skill guards on source OOF only.
  risk=st@[.22,.14,.12,.12,.20]+.1*(cs+ds)
  penalty=max(0.,.95-R.min())+max(0.,acc0-acc-.01)
  pred.append([mode,reg,c,k,*st,cs,ds,acc0,acc,R.min(),risk,penalty])
 t=np.array(pred)
 idx=min(range(len(t)),key=lambda i:(t[i,-1]>1e-9,t[i,-1],t[i,-2],-t[i,-4]))
 mode,reg,c,k=t[idx,:4]
 q=est(m['v'],s,y,r,int(mode),reg);q.update(c=np.array(c),d=np.array(k))
 return q,t,idx
fields=['mu','sd','W','mode','reg','c','d']
def params(M,i):return {k:M[k+str(i)]for k in fields}
def fit(d):
 a=meta(d,0);s=a.s;y=a.y;r=a.run;m=bundle(d,0)
 outp={};fit=np.zeros_like(m['h']);xx=np.zeros((len(fit),48))
 for i in range(7):
  tr=r!=i
  q,t,j=pick(sub(m,tr),s[tr],y[tr],r[tr])
  outp.update({k+str(i):v for k,v in q.items()})
  outp['grid'+str(i)]=t;outp['id'+str(i)]=j
  if i==0:
   outp['refit']=correct(m,q)
   stamp(d,'chosen',np.round(t[j],4))
  else:
   fit[~tr]=correct(sub(m,~tr),q);xx[~tr]=estimate(m['v'][~tr],q)
   outp['mult'+str(i)]=np.array([float(q['c']),float(q['d'])])
 outp['h0']=fit;outp['x0']=xx
 np.savez_compressed(facts/f'{d}_fit.npz',**outp)
def apply(d):
 M=dict(np.load(facts/f'{d}_fit.npz'));q=params(M,0)
 m=bundle(d,1)
 M['h1']=correct(m,q);M['x1']=estimate(m['v'],q)
 for j in range(0,len(m['h']),57):
  sl=slice(j,j+1);assert np.allclose(correct(sub(m,sl),q),M['h1'][sl])
 np.savez_compressed(facts/f'{d}_model.npz',**M)

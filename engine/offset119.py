"""V119. Frozen branch inputs. fit() sees registered training folds only. calibrate() acts on one trial."""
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


def model(d):return dict(np.load(facts/f'{d}_diff.npz'))
def current(d,i):
 v=views(d,i);m=load_layers(d,i);z=model(d)
 m['delta']=original(d,i)-z['c'+str(i)];m['v']=v[:,1:]
 old=tail(m['base'],m)-m['delta']
 assert abs(old-z['c'+str(i)]).max()<1.e-6
 if i:assert np.allclose(m['delta'],(features(v)-z['center'])@z['W'])
 return m,z['c'+str(i)]

def tail(b,m):
 x=b-m['offset'];x=x-x.mean(-1,keepdims=True);x=x/np.sqrt(np.mean(x*x,axis=1,keepdims=True)+.45**2)
 z=x-np.einsum('ni,nij->nj',softmax(x,axis=1),m['matrix'])
 D=m['local']+np.einsum('ni,nij->nj',softmax(z/.65,axis=1)-.25,m['cross'])
 D-=D.mean(1,keepdims=True)
 return softmax(z/.48,axis=1)-D*np.minimum(1,.225/np.linalg.norm(D,axis=1,keepdims=True).clip(1e-12))

pairs=np.array(list(combinations(range(4),2)))
P=np.eye(4)[pairs[:,0]]-np.eye(4)[pairs[:,1]]
def ops(s,y,r):
 s=np.unique(s,return_inverse=True)[1]
 k=s.max()+1
 U=np.eye(4*k)[s*4+y].T
 C=np.stack([U*m for m in [r>0,r<=3,r>3]])
 assert C.sum(2).min()>0
 return (C/C.sum(2,keepdims=True)).reshape(3,k,4,len(s))
def distances(h,op,ref):
 x=P@op[0].mean(0)@h;z=P@op[0].mean(0)@ref
 return np.sum(x*z,axis=1)/np.sum(z*z,axis=1)

def oldw(d,i):return load_layers(d,i)['w16']
def bundle(d,i):
 m,h=current(d,i);m.update(alpha=oldw(d,i),h=h)
 assert np.max(np.abs(np.einsum("nb,nbj->nj",m['alpha'],m['v'])-m['base']))<1e-6
 return m
def sub(m,z):return {k:x[z]for k,x in m.items()}


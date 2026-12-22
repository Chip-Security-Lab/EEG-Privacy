"""Original numerical kernels. Loaded by engine/core.py with the native channel count."""
def five(w):
    z=spec(w);out=[]
    for l,h in ((1,4),(4,8),(8,13),(13,30),(30,46)):
        b=z[...,l:h].reshape(len(w),NC,-1)
        x=np.concatenate([b.real,b.imag],axis=2)
        p=np.sum(x*x,axis=2).clip(1e-18)
        e=np.log(p);e-=e.mean(1,keepdims=True)
        u=x/np.sqrt(p[:,:,None])
        out.extend([e,(u@u.transpose(0,2,1))[:,I,J]])
    return np.hstack(out).astype('f4').astype('f8')

def fit(x,f,s,y,run):
    n=len(y);mu=x.mean(0);sd=x.std(0).clip(1e-6)
    A=des(x,f,mu,sd)
    op=np.eye(36)[4*s+y].T
    op/=op.sum(1,keepdims=True)
    Y=op.reshape(9,4,n).mean(0)
    T=orth(Y@A)
    # project off the measured public class averages, preserving them in expectation before clipping
    A-=(A@T.T)@T
    B=op-np.tile(Y,(9,1))
    # block-wise offsets, corrected for the true class mix in the block
    R=np.eye(54)[6*s+run.astype(int)-1].T
    R=R[R.sum(1)>0];R/=R.sum(1,keepdims=True)
    R=R-(R@np.eye(4)[y])@Y
    P=softmax(f/.48,axis=1)
    D=np.vstack([.78*B/6,R/np.sqrt(len(R))])
    Z=D@A
    # solve ridge over observed contrast span, plus trial-energy shrinkage
    U=orth(Z)
    V=A@U.T;M=D@V
    W=U.T@np.linalg.solve(M.T@M+.14*(V.T@V)/n+.020*np.eye(len(U)),M.T@(D@P))
    assert abs(Y@(A@W)).max()<1.e-7 and abs(Y@(des(x,f,mu,sd)@W)).max()<1.e-7
    return dict(mu=mu,sd=sd,W=W)

def des(x,f,mu,sd):
    b=((x-mu)/sd).clip(-4,4)/np.sqrt(x.shape[1])
    p=softmax(f/.65,axis=1)-.25
    return np.column_stack([b,.55*(b[:,:,None]*p[:,None,:]).reshape(len(b),-1)])

def apply(x,f,conf):
    P=softmax(f/.48,axis=1)
    delta=des(x,f,conf['mu'],conf['sd'])@conf['W']
    u=delta-delta.mean(1,keepdims=True)
    return P-u*np.minimum(1,.225/np.linalg.norm(u,axis=1,keepdims=True).clip(1.e-12))

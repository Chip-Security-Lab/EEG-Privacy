"""Original numerical kernels. Loaded by engine/core.py with the native channel count."""
def blocks(s,y):
    b=np.eye(36)[4*s+y].T
    assert np.all(b.sum(1)>0)
    return (b/b.sum(1,keepdims=True)).reshape(9,4,-1)

def transform(x,scale):
    v=(x-x.mean(2,keepdims=True))/scale[:,None,None]
    return v/np.maximum(1,np.sqrt((v*v).mean(2,keepdims=True))/2)

def fit_joint(x,s,y,lam):
    # source-only class-conditional contrast penalty
    scale=np.sqrt(np.mean((x-x.mean(2,keepdims=True))**2,axis=(1,2))).clip(1.e-6)
    v=transform(x,scale)
    z=v.reshape(len(x),-1)
    B=blocks(s,y)
    M=(B.reshape(36,-1)@v.transpose(1,0,2).reshape(len(y),-1)).reshape(9,4,-1,4)
    D=M-M.mean(0,keepdims=True)
    G=D.mean(1).transpose(1,0,2).reshape(len(x),-1)
    J=D.transpose(2,0,1,3).reshape(len(x),-1)
    S=G@G.T/G.shape[1]+.1*(J@J.T/J.shape[1])
    prior=np.zeros(len(x));prior[0]=.65
    a=np.arange(len(y))
    def obj(w):
        h=(w@z).reshape(-1,4)
        loss=(logsumexp(h,axis=1)-h[a,y]).mean()+.0125*np.sum((w-prior)**2)+lam*(w@S@w)
        p=softmax(h,axis=1);p[a,y]-=1
        g=(z@p.ravel())/len(y)+.025*(w-prior)+2*lam*S@w
        return loss,g
    opt=minimize(obj,prior,jac=True,bounds=[(.28,3)]+[(0,1)]*(len(x)-1),method='L-BFGS-B')
    assert opt.success
    return np.array([opt.x,scale])

def score(x,f):
    w,scale=f
    return np.einsum('b,bik->ik',w,transform(x,scale))

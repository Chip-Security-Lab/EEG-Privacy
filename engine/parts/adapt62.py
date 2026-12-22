"""Original numerical kernels. Loaded by engine/core.py with the native channel count."""
def views_from(scores,mix):
    z=transform(scores,mix[1]).transpose(1,0,2)
    return z

def specfit(z,s,y,run,w,lam=.04,mu=.05):
    b=cell_operator(s,y)
    J=(b.reshape(36,-1)@z.reshape(len(y),-1)).reshape(9,4,z.shape[1],4)
    J=J-J.mean(1,keepdims=True)
    avg=J.mean(0)
    # anchor contribution of the response of each head to common direction
    gain=np.sum(J*avg[None],axis=(1,3))/(np.sum(avg*avg,axis=(0,2))+1e-6)
    stable=np.zeros(z.shape[1]);stable[[5,6,8,10]]=1
    weights=[]
    for i in range(9):
        pick=s==i;ix=run[pick];v=z[pick].transpose(1,0,2);c=y[pick]
        Z=v.reshape(len(v),-1)
        a=np.arange(len(c))
        prior=w*np.sqrt(np.clip(gain[i],.02,1.2))
        # penalize static/covariance components that fail to carry the common task contrasts
        penalty=lam*(1-stable)*np.clip(1.5-gain[i],.05,2.)
        def f(t):
            g=(t@Z).reshape(-1,4)
            r=g-g.mean(0)
            value=(logsumexp(r,axis=1)-r[a,c]).mean()+mu*np.sum((t-prior)**2)+penalty@(t*t)
            P=softmax(r,axis=1);P[a,c]-=1;P-=P.mean(0)
            grad=Z@P.ravel()/len(c)+2*mu*(t-prior)+2*penalty*t
            return value,grad
        res=minimize(f,prior,jac=True,method='L-BFGS-B',bounds=[(0,1)]*len(w))
        weights.append(res.x)
    W=np.array(weights)
    D=np.einsum('skn,njl,sj->skl',b,z,W,optimize=True)
    center=D.mean(1)
    return W,center

def adaptive(z,q,W,C,ratio=1.):
    return np.einsum('nj,njk->nk',q@W,z)-ratio*q@C

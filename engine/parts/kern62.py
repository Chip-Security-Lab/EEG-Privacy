"""Original numerical kernels. Loaded by engine/core.py with the native channel count."""
def basis_feat(x):
    a=fft.rfft(np.asarray(x,dtype='f8').reshape(-1,22,3,250),axis=-1,norm='ortho')[...,13:30]
    p=np.log((abs(a)**2).sum(-1).clip(1e-12))
    g=np.log(np.exp(p).sum(-1));g-=g.mean(1,keepdims=True)
    b=a.reshape(len(a),22,-1)
    cov=(b@b.conj().transpose(0,2,1)).real
    cov/=cov.trace(axis1=1,axis2=2)[:,None,None].clip(1e-12)
    e,U=np.linalg.eigh(.90*cov+.10*np.eye(22)/22)
    M=(U*np.log(e)[:,None,:])@U.transpose(0,2,1)
    l,r=np.triu_indices(22,1)
    return np.column_stack([g,p.reshape(len(a),-1),p.std(2),M[:,l,r]])

def fit_weights(f,s,y):
    mu=f.mean(0);sd=f.std(0).clip(1e-9)
    x=(f-mu)/sd
    m=cell_operator(s,y).mean(1)@x
    r=x-m[s]
    B=linalg.solve(r.T@r/len(f)+.4*np.eye(x.shape[1]),m.T,assume_a='pos')
    a=B/sd[:,None];c=mu@a+.5*np.einsum('ij,ji->i',m,B)
    return a,c

def affinity(f,A,b):
    return softmax((f@A-b)/4.,axis=1)

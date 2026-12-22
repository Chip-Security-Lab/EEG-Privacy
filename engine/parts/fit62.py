"""Original numerical kernels. Loaded by engine/core.py with the native channel count."""
def cell_operator(s,y):
    c=np.eye(36)[s*4+y].T
    if not(c.sum(1)>0).all():raise ValueError('empty group')
    return (c/c.sum(1,keepdims=True)).reshape(9,4,-1)

def interactions(M):
    group=M.mean(0,keepdims=True)
    offsets=M.mean(1,keepdims=True)-group.mean(1,keepdims=True)
    return M-group-offsets,offsets

def matched(h,z,s,y,ridge=.20,shrink=1.,temp=1.,bias_w=1.):
    cell=cell_operator(s,y)
    P=phi(h,z,temp)
    B=cell@P
    C=B.mean(0)
    N=np.eye(P.shape[1])-np.linalg.pinv(C,rcond=1.e-8)@C
    A=(B@N).reshape(36,-1)
    Y=cell@h
    D,b=interactions(Y)
    target=(D+bias_w*b).reshape(36,4)
    W=shrink*N@np.linalg.solve(A.T@A+ridge*np.eye(A.shape[1]),A.T@target)
    U=Y-B@W
    assert np.max(abs(C@W))<1.e-7
    return W

def phi(h,z,temp=1.):
    # z: deviations of local EEG background projected on train set. p is soft, not a true label.
    p=softmax(h/temp,axis=1)
    return (z[:,:,None]*p[:,None,:]).reshape(len(h),-1)

def calibrate(h,z,coef,temp=1.):
    return h-phi(h,z,temp)@coef

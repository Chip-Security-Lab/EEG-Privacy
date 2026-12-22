from native import *
def rotate(base,w,rng):
    # Exact incremental cost: 4*|base||new|*(1-cos(phi)), including the negative frequencies.
    # Use 3-point angle distribution and budget for worst case cost. No angle-based selection.
    base=np.asarray(base,dtype='f8');w=np.asarray(w,dtype='f8')
    z=ep.spec(w);x=ep.spec(base)
    M=z[...,1:30];L=x[...,1:30]
    n=len(z)
    budget=np.maximum(0,(.09998*ep.norms(base))**2-ep.norms(w-base)**2)
    # include float rounding left over from the original inverse transform
    cost=(6*np.abs(M)*np.abs(L)+4*np.abs((M*L.conj()).imag)).reshape(n,-1)
    priority=np.broadcast_to(np.repeat([3,4,5,17],[3,4,5,17])[None,None,None,:],M.shape).astype(float)
    priority[:,0,:,:7]*=.50
    order=np.argsort(cost*priority.reshape(n,-1),axis=1)
    rank=np.argsort(order,axis=1)
    cum=np.cumsum(np.take_along_axis(cost,order,axis=1),axis=1)
    take=(rank<(cum<=budget[:,None]).sum(1)[:,None]).reshape(M.shape)
    theta=rng.integers(-1,2,size=M.shape)*take*(2*np.pi/3)
    M*=np.exp(1j*theta)
    return np.ascontiguousarray(ep.back(z),dtype='f4'),(theta!=0).sum(axis=(1,2,3))

"""Original numerical kernels. Loaded by engine/core.py with the native channel count."""
def features(w):
    n=len(w)
    z=fft.rfft(np.asarray(w,'f8').reshape(-1,22,3,250),axis=3,norm='ortho')
    i,j=np.triu_indices(22,1);items=[]
    for lo,hi in bins:
        a=z[...,lo:hi]
        x=a.reshape(n,22,-1)
        R=(x@x.conj().swapaxes(1,2)).real
        R=22.*R/np.trace(R,axis1=1,axis2=2)[:,None,None].clip(1e-12)
        ev,q=np.linalg.eigh(.94*R+.06*np.eye(22))
        L=(q*np.log(ev.clip(1e-12))[:,None,:])@q.transpose(0,2,1)
        items.append(np.concatenate([np.diagonal(L,axis1=1,axis2=2),np.sqrt(2)*L[:,i,j]],axis=1))
    return np.array(items)

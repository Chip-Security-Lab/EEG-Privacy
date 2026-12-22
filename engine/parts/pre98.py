"""Original numerical kernels. Loaded by engine/core.py with the native channel count."""
def ref98(w):
    return np.median(np.hstack([np.linalg.norm(bandnorms(center98(w[i:i+64])),axis=1)for i in range(0,len(w),64)]))

def center98(w):
    x=w.astype('f8').reshape(len(w),w.shape[1],3,250)
    x-=x.mean(-1,keepdims=True)
    z=fft.rfft(x.transpose(0,2,1,3),axis=-1,norm='ortho')
    z[...,0]=0
    return z

def pre98(w,ref):
    z=center98(w);amp=np.linalg.norm(bandnorms(z),axis=1)
    a=np.divide(ref,amp,out=np.zeros(len(z)),where=amp>0)
    return np.ascontiguousarray(fft.irfft(z*a[:,None,None,None],n=250,norm='ortho').transpose(0,2,1,3).reshape(w.shape),dtype='f4')

def batch98(fn,w):return np.vstack([fn(w[i:i+72])for i in range(0,len(w),72)])

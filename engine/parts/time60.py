"""Original numerical kernels. Loaded by engine/core.py with the native channel count."""
def temporal(w):
    w=np.array(w,dtype='f8')
    mid=w-w.mean(1,keepdims=True)
    def filt(z,l,h):
        return signal.sosfiltfilt(signal.butter(3,[l,h],fs=250,btype='bandpass',output='sos'),z,axis=-1)
    def normed(x):
        x=x-x.mean(-1,keepdims=True)
        return np.clip(x/(np.sqrt((x*x).mean(-1,keepdims=True))+1.e-9),-4.,4.)
    def feats(x):return x.reshape(len(w),-1)
    def whiten(x):
        return x/(np.median(np.std(x,axis=2),axis=1)[:,None,None]+1e-8)
    def erp(x):
        v=normed(filt(x,.5,9.))
        return v.reshape(len(w),22,50,15).mean(-1)
    feat={}
    feat['slow']=feats(erp(w));feat['slowcar']=feats(erp(mid))
    pows=[];deltas=[];cor=[];pairs=[]
    upper=np.triu_indices(22,1)
    for lo,hi in [(1,5),(5,8),(8,12),(12,16),(16,24),(24,34),(34,45)]:
        a=filt(mid,lo,hi)
        p=(a.reshape(-1,22,6,125)**2).mean(-1).clip(1e-18)
        lp=np.log(p)
        pows.append(feats(lp-lp.mean(1,keepdims=True)))
        deltas.append(feats(lp-lp.mean(2,keepdims=True)))
        v=a/(np.linalg.norm(a,axis=2,keepdims=True)+1e-10)
        cor.append((v@v.transpose(0,2,1))[:,upper[0],upper[1]])
        # 前一秒与后两秒的空间协方差之差
        if 7<lo<30:
            A=250
            b=a[:,:,:A];c=a[:,:,A:]
            def cv(q):
                a=q@q.transpose(0,2,1)
                a/=np.trace(a,axis1=1,axis2=2).clip(1e-12)[:,None,None]
                return a[:,upper[0],upper[1]]
            pairs.append(cv(c)-cv(b))
    feat['loc']=np.column_stack(pows)
    feat['diff']=np.column_stack(deltas)
    feat['corr']=np.column_stack(cor)
    feat['drift']=np.column_stack(pairs)
    # 正弦/余弦同频内积随时间的变化，无需当前真实类别
    return feat

def fit(x,y,q):
    mu=x.mean(0);sd=x.std(0).clip(1.e-6)
    x=(x-mu)/sd;t=np.eye(4)[y]-.25
    if x.shape[1]>len(x):
        k=x@x.T;lam=np.trace(k)/len(k)
        P=x.T@linalg.solve(k+lam*np.eye(len(k)),t,assume_a='pos')
    else:
        k=x.T@x;lam=np.trace(k)/len(k)
        P=linalg.solve(k+lam*np.eye(len(k)),x.T@t,assume_a='pos')
    return ((q-mu)/sd)@P,mu,sd,P

"""Original numerical kernels. Loaded by engine/core.py with the native channel count."""
def view(w,kind):
    w=np.asarray(w,dtype='f4')
    assert w.ndim==3 and w.shape[1:]==(22,750) and np.isfinite(w).all()
    if kind=='raw':return np.ascontiguousarray(w)
    x=w.astype('f8')
    # 全部统计只在本试次内部，IIR 的双向滤波也只用这个已收齐的三秒窗。
    if kind=='band':
        sos=signal.butter(4,[3.,42.],btype='bandpass',fs=250.,output='sos')
        x=signal.sosfiltfilt(sos,x,axis=-1)
    elif kind=='contrast':
        sos=signal.butter(3,[1.,85.],btype='bandpass',fs=250.,output='sos')
        x=signal.sosfiltfilt(sos,x,axis=-1)
        x-=0.92*x.mean(1,keepdims=True)
    else:raise ValueError(kind)
    x-=x.mean(2,keepdims=True)
    v=(x*x).mean(2,keepdims=True)
    # 保留电极之间的相对幅度，收缩单电极增益波动
    g=np.median(v,axis=1,keepdims=True)
    a=0.40 if kind=='band' else 0.15
    x=x/np.sqrt((1-a)*g+a*v+1.e-10)
    return np.ascontiguousarray(np.clip(x,-6.0,6.0),dtype='f4')

def train(u,y,seed):
    net.seed=seed
    a=torch.as_tensor(u,device=net.device).unsqueeze(1)
    sd,mu=torch.std_mean(a,dim=(0,3),correction=0,keepdim=True)
    sd=sd.clamp_min(1.e-6)
    mdl=net.fit((a-mu)/sd,y,4)
    return mdl,sd,mu

@torch.inference_mode()
def predict(m,x):
    mdl,sd,mu=m
    return torch.cat([mdl((a-mu)/sd)for a in torch.as_tensor(x,device=net.device).unsqueeze(1).split(128)]).cpu().numpy()

def save_model(m,p):
    torch.save(dict(state=m[0].state_dict(),sd=m[1],mu=m[2]),p)

from native import *
def centered(w):
    x=np.array(w,dtype='f8').reshape(-1,22,3,250)
    x-=x.mean(axis=-1,keepdims=True)
    z=fft.rfft(x.transpose(0,2,1,3),axis=-1,norm='ortho')
    z[...,0]=0
    return z
BANDS=((1,4),(4,8),(8,13),(13,30),(30,46))
def bandnorms(z):
    return np.column_stack([np.sqrt(2)*ep.norms(z[...,lo:hi])for lo,hi in BANDS])
def parameters(w):
    b=np.vstack([bandnorms(centered(w[t:t+96]))for t in range(0,len(w),96)])
    p=b*b
    valid=p.sum(1)>0
    p=p[valid]/p[valid].sum(1,keepdims=True)
    m=np.median(p,axis=0)
    if min(m)<=0:raise ValueError('degenerate calibration')
    return np.sqrt(m/m.sum())*10*np.sqrt(22*750)
def realpack(z):
    v=np.concatenate([np.sqrt(2)*z[...,:-1].real,np.sqrt(2)*z[...,:-1].imag,z[...,-1:].real],-1)
    return v
def unpack(v):
    a=(v[...,:79]+1j*v[...,79:158])/np.sqrt(2)
    return np.concatenate([a,v[...,-1:]],axis=-1)
def normalize(w,target):
    z=centered(w);n=bandnorms(z)
    for j,(lo,hi)in enumerate(BANDS):
        val=np.divide(target[j],n[:,j],out=np.zeros(len(z)),where=n[:,j]>0)
        z[...,lo:hi]*=val[:,None,None,None]
    x=realpack(z[...,46:])
    r=np.linalg.norm(x,axis=(-2,-1),keepdims=True)
    z[...,46:]=unpack(np.divide(x,r,out=np.zeros_like(x),where=r>0))
    return np.ascontiguousarray(z,dtype='c8')
def make(t,target,train):
    z=np.empty((len(t.w),3,22,126),dtype='c8')
    for i in range(0,len(z),96):z[i:i+96]=normalize(t.w[i:i+96],target)
    fake=np.full(len(z),-1,int)
    return ep.Data(z,t.s if train else fake,t.y if train else fake,t.gr if train else fake,np.full(len(z),int(not train)),np.arange(len(z))+100000*int(not train),250,list(ep.CHANNELS))
def tail(z,rng):
    a=realpack(np.asarray(z,dtype='c16'))
    y=rng.standard_normal(a.shape)+0.04*a
    y*=np.sqrt(22*250)/np.linalg.norm(y,axis=(-2,-1),keepdims=True)
    return unpack(y)
def carrier(tr,te,initial,seed,stream):
    spectra=[np.zeros_like(t.z)for t in (tr,te)]
    scale={};counts=[]
    for i,k in enumerate(ep.ORDER):
        mask=ep.masks(250)[k]
        left,right=initial[k];scale[k]=ep.scale_from_raw(tr.z[...,mask])
        state=ep.calibrated_parameters(left)
        for j,old in enumerate((left,right)):
            tmp,stat=ep.perturb(old,scale[k],state,ep.RETAIN,seed+(38021 if not j else 64579+stream)+101*i)
            spectra[j][...,mask]=tmp
            counts.append([k,j,stat['capped_fraction']])
    for j,(t,z)in enumerate(zip((tr,te),spectra)):
        z[:]=ep.add_phase_noise(z,ep.DEFAULT_PHASE,250,seed+(8421 if not j else 12721+stream),scale,[0.,0.])[0]
        rng=np.random.default_rng([seed,77119 if not j else 77701,stream if j else 0])
        for i in range(0,len(z),80):
            z[i:i+80,...,46:]=tail(t.z[i:i+80,...,46:],rng)
        assert not np.any(z[...,0])
    L=ep.geometry(250);model=ep.delta_fit(spectra[0],tr,L)
    waves=[]
    for z in spectra:
        v,_=ep.transform(z,L,model,ep.DELTA_COMPRESSION,250);v[...,0]=0
        waves.append(np.ascontiguousarray(ep.reconstruct_waveform(v,250)))
    return waves,counts
# Keep all fitting-side random draws identical to V64, change held-out draws only.
import inspect
FROZEN_FUNCS=(ep.fit_energy_shape_phase,ep.fit_spatial_component)
def refresh(stream):
    for fn,offset in zip(FROZEN_FUNCS,[202,402]):
        src=inspect.getsource(fn)
        target='rng_te = np.random.default_rng(seed + '+str(offset)+')'
        assert src.count(target)==1
        src=src.replace(target,'rng_te = np.random.default_rng(seed + '+str(offset+stream)+')')
        exec(compile(src,'round66_eval','exec'),vars(ep))

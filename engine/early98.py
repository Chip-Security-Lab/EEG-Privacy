"""Native-electrode extension of V64, V83–85 and V87. All fixed parameters use training examples only."""
from native import *
import phase61,scipy.linalg as linalg
from scipy.linalg import eigh,helmert
from types import SimpleNamespace as NS
import gc
def setup(d):
    global NC,NE,NN,I,J,m,M0,M1
    NC=ch(d);NE=NC*(NC-1)//2;NN=2*NC-1
    I,J=np.triu_indices(NC,1);m=NS(ii=I,jj=J)
    assert len(I)==NE
    M0=np.ones((1,NC))/np.sqrt(NC);M1=linalg.helmert(NC)
    for fn in ('spec','back'):
        if not hasattr(ep,'orig'+fn):setattr(ep,'orig'+fn,getattr(ep,fn))
        setattr(ep,fn,change(getattr(ep,'orig'+fn),{'22':str(NC)}))
def work64(d,r):
    setup(d);p=out98(d);a,b=src98(d);q=np.load(p/'scores.npy')
    a0,b0=[np.load(p/f'base{r}_{j}.npy',mmap_mode='r')for j in [0,1]]
    scores=ep.soft(ep.unitrows(q@ep.h4.T))
    def band(w):return batch98(lambda u:ep.bandbeta(ep.spec(u)[...,13:30])[0],w)
    x,z=band(a.w),band(a0)
    V=[]
    for h in range(7):
        ix=a.run!=h
        V.append(ep.h4@ep.fitG(x[ix],z[ix],NS(s=a.s[ix],y=a.y[ix])))
    V=np.stack(V)
    def run(t,w,j):
        rng=np.random.default_rng([r,188107,j+(790001 if j else 0)])
        prob=scores[:len(a.s)] if j==0 else scores[len(a.s):]
        delta=np.empty((len(w),NC))
        for h in [0] if j else range(1,7):
            ix=np.arange(len(w)) if j else np.flatnonzero(a.run==h)
            delta[ix]=prob[ix]@V[h]
        Y=[]
        for i in range(0,len(w),48):
            s=w[i:i+48];q=ep.gain(s,delta[i:i+48])
            y=phase61.rotate(s,q,rng)[0]
            assert np.max(norm(y.astype(float)-s)/norm(s.astype(float)))<=.10001
            Y.append(y)
        return np.vstack(Y)
    return [run(a,a0,0),run(b,b0,1)],V
def spec(w):return fft.rfft(np.asarray(w,dtype='f8').reshape(-1,NC,3,250),norm='ortho')
def norm(z):return np.sqrt(np.square(z).sum(tuple(range(1,z.ndim)))).clip(1e-20)
def topgram(z,rank):
    n,p=z.shape
    if p<=n:
        val,U=eigh(z.T@z,subset_by_index=(p-rank,p-1))
    else:
        val,U=eigh(z@z.T,subset_by_index=(n-rank,n-1))
        assert val.min()>0
        U=(z.T@U)/np.sqrt(val)
    return val,U
def cells(X,s,y):
    M=np.eye(36)[s*4+y].T
    return ((M/M.sum(1,keepdims=True))@X).reshape(9,4,-1)
def power(b):
    return 2*np.sum(abs(b)**2,axis=-1)
def rel(b):
    L=np.log(power(b).clip(1e-20));return L-L.mean(1,keepdims=True)
def beta(z):
    u=z/np.linalg.norm(z,axis=2,keepdims=True).clip(1e-12)
    v=z/np.maximum(abs(z),1e-12)/np.sqrt(51)
    def corr(q):
        c=(q@q.conj().swapaxes(1,2))[:,m.ii,m.jj]
        return np.column_stack([c.real,c.imag])
    return np.column_stack([corr(u),corr(v)])

def fx(x,s,y):
    p=cells(x,s,y);mu=p.mean((0,1))
    t=p.mean(0)-mu;i=p.mean(1)-mu
    e=p-mu-t[None,:,:]-i[:,None,:]
    return t,i,e.reshape(36,-1),mu
def invsolve(H,x):
    return x-(x@H.T)@linalg.solve(np.eye(len(H))+H@H.T,H,assume_a='pos')
def orth(x):
    u,s,v=linalg.svd(x,full_matrices=False)
    return v[s>s[0]*1e-8]

def cal83(X,a):
    mean=X.mean(0);sd=X.std(0).clip(1e-6)
    x=(X-mean)/sd
    t,i,e,mu=fx(x,a.s,a.y)
    # within-task second moments in standardized coordinates
    q=(x*x-1)/np.sqrt(2.)
    t2,i2,e2,mu2=fx(q,a.s,a.y)
    T=orth(invsolve(np.vstack([i/3,e/6]),t))
    M=np.column_stack([i,i2])
    N=np.column_stack([t,t2]);H=np.column_stack([e,e2])
    D=invsolve(np.vstack([N/2,H/6]),M)
    D[:,:(4*NE)]-=(D[:,:(4*NE)]@T.T)@T
    B=orth(D)
    assert T.shape==(3,(4*NE))and B.shape==(8,(8*NE))
    assert np.max(abs(B[:,:(4*NE)]@T.T))<1e-8


    return NS(mean=mean,sd=sd,T=T,L=B[:,:4*NE],D=B[:,4*NE:],mu=mu,mu2=mu2)
def half(s,y,run,x):
    u=run<=3
    return [fx(x[h],s[h],y[h])for h in [u,~u]]
def reliable(p,q,k):
    # Top linear combinations with large early-late cross-products in training only.
    H=(p@q.T+q@p.T)/2
    a,u=eigh(H)
    vals=a[::-1][:k]
    t=(u[:,::-1][:,:k].T@(p+q))
    return np.linalg.qr(t.T)[0].T,vals


def fit84(a,X,c):
    z=(X-c.mean)/c.sd
    f=np.column_stack([z,(z*z-1)/np.sqrt(2)])
    O=np.vstack([np.column_stack([c.L,c.D]),np.column_stack([c.T,np.zeros_like(c.T)])])
    p,q=half(a.s,a.y,a.run,f)
    def cond(e):return e-(e@O.T)@O
    Y,vb=reliable(cond(p[2]),cond(q[2]),8)
    assert np.max(abs(Y@O.T))<1e-6
    # Learn a low-dimensional conditional covariance contrast on beta edges, insensitive to task axes
    z0=z-c.mu
    zt=z0-(z0@c.T.T)@c.T


    val,U=topgram(zt,24);val/=len(z)
    P=U.T/np.sqrt(val[:,None].clip(1e-6))
    coord=z0@P.T
    within=coord-cells(coord,a.s,a.y)[a.s,a.y]
    gram=cells((within[:,:,None]*within[:,None,:]).reshape(len(z),-1),a.s,a.y).mean(1)
    H=orth(gram-gram.mean(0))
    assert H.shape[0]==8
    scores=(coord[:,:,None]*coord[:,None,:]).reshape(len(z),-1)@H.T
    val0=scores.mean(0);std0=scores.std(0).clip(1e-6)


    return NS(**vars(c),Y=Y,P=P,H=H.reshape(8,24,24),mc=val0,sc=std0)
def score(x,c):
    z=(x-c.mean)/c.sd
    u=(z-c.mu)@c.P.T
    a=(z-c.mu)@np.vstack([c.L,c.Y[:,:(4*NE)]]).T+((z*z-1)/np.sqrt(2)-c.mu2)@np.vstack([c.D,c.Y[:,(4*NE):]]).T
    q=((u[:,:,None]*u[:,None,:]).reshape(len(x),-1)@c.H.reshape(8,-1).T-c.mc)/c.sc
    return np.column_stack([a,q]),(z-c.mu)@c.T.T
def jac84(b,x,c):
    p=b/np.linalg.norm(b,axis=2,keepdims=True).clip(1e-12)
    u=b/np.maximum(abs(b),1e-12)/np.sqrt(51)
    Z=(x-c.mean)/c.sd
    e=(Z-c.mu)@c.P.T
    C=2*((e[:,None,None,:]@c.H[None])[:,:,0]@c.P)/c.sc[None,:,None]
    M=np.vstack([c.L,c.Y[:,:(4*NE)]]);D=np.vstack([c.D,c.Y[:,(4*NE):]])
    A=np.concatenate([M[None]+np.sqrt(2)*D[None]*Z[:,None],C,np.broadcast_to(c.T,(len(b),3,(4*NE)))],axis=1)/c.sd
    def grad(q,z):
        K=np.zeros((len(b),27,NC,NC),dtype='complex128')
        H=q[:,:,:NE]+1j*q[:,:,NE:]
        K[:,:,m.ii,m.jj]=H
        K[:,:,m.jj,m.ii]=H.conj()
        return ((K.reshape(len(b),27*NC,NC)@z).reshape(len(b),27,NC,51)*z[:,None].conj()).imag
    return (grad(A[:,:,:(2*NE)],p)+grad(A[:,:,(2*NE):],u)).reshape(len(b),27,-1)
def bst(b,c,nw):
    x=beta(b)
    h,t=score(x,c);J=jac84(b,x,c)
    P=abs(b.reshape(len(b),-1))**2
    D=1/(P+.05*P.mean(1,keepdims=True))
    G=J*D[:,None,:]
    gram=G@J.swapaxes(1,2)
    rhs=np.column_stack([-np.repeat([.8,.65,.5],8)*h,0*t])
    dual=np.linalg.solve(gram,rhs[...,None])
    dt=(G.swapaxes(1,2)@dual).reshape(len(b),-1)
    residual=norm((J@dt[...,None])[...,0]-rhs)
    assert np.max(residual)<1e-6
    cap=np.minimum(1,np.minimum(1.1/np.max(abs(dt),1).clip(1e-12),.048*nw/np.sqrt(2*np.sum(dt**2*P,1)).clip(1e-12)))
    phase=dt.reshape(b.shape)
    for attempt in range(7):
        B=b*np.exp(1j*cap[:,None,None]*phase)
        hh,tt=score(beta(B),c)
        ok=(norm(hh)<=norm(h)*(1-.25*cap)+1e-8)&(norm(tt-t)<=.06*norm(h[:,:8])+1e-8)
        if ok.all():break
        cap=np.where(ok,cap,.5*cap)
    if not ok.all():
        B[~ok]=b[~ok];cap[~ok]=0
        hh,tt=score(beta(B),c)
    return B,np.column_stack([norm(h),norm(hh),norm(t),norm(tt-t),cap,residual,np.sqrt(2)*norm(abs(B-b))/nw])


def vec(w):
    z=spec(w)
    b=z[...,13:30].reshape(len(z),NC,-1)
    f=z[:,:,0,1:8].reshape(len(z),-1)
    u=f/abs(f).clip(1e-14)
    return np.log(power(b).clip(1e-20)),np.column_stack([u.real,u.imag])

def contrasts(x,s,y,block):
    v=[]
    for mask in [block<=3,block>3]:
        ids=s[mask]*4+y[mask]
        arr=np.zeros((36,x.shape[1]))
        np.add.at(arr,ids,x[mask])
        arr/=np.bincount(ids,minlength=36)[:,None]
        arr=arr.reshape(9,4,-1)
        contrasts=arr-arr.mean(0)
        main=contrasts.mean(1)
        task=arr.mean(0)-arr.mean((0,1))
        v.append((contrasts.reshape(36,-1)/6,task/2,main/3,(contrasts-main[:,None,:]).reshape(36,-1)/6))
    return v
def stable(l,r):
    # cross Gram in feature space, equivalent thin QR for phase
    if l.shape[1]<=36:
        H=l.T@r
        w,u=np.linalg.eigh((H+H.T)/2)
        return w[::-1],u.T[::-1]
    p,t=np.linalg.qr(np.vstack([l,r]).T,mode='reduced')
    H=t[:,:36]@t[:,36:].T
    w,u=np.linalg.eigh((H+H.T)/2)
    return w[::-1],u.T[::-1]@p.T
def calc(x,a,perms,idx):
    sig=np.sqrt(x.var(0).mean()).clip(1e-9)
    x=(x-x.mean(0))/sig
    l,q=contrasts(x,a.s,a.y,a.run)
    eig,U=stable(l[0],q[0])
    n=[]
    for ids in perms:
        m,b=contrasts(x,ids,a.y,a.run)
        n.append(stable(m[0],b[0])[0][0])
    tau=max(0,np.sort(n)[189])  # 190th among 199, strict exceedance
    K=int(np.sum(eig>tau))
    u=U[:K]
    tt=((l[1]@u.T)*(q[1]@u.T)).sum(0).clip(0)
    rho=eig[:K]
    # unique optimum of weighted squared projected energy deviation under directional cap
    lam=(rho-tau)/(rho+2*tt+1.e-8)
    gain=np.minimum(.85,lam)
    scale=(x@u.T).std(0)*sig
    diagnostic=np.array([eig[0],tau,(1+np.sum(n>=eig[0]))/200,K,np.sum(l[1]*q[1]),np.sum(l[2]*q[2]),np.sum(l[3]*q[3]),x.shape[1],sig])
    return {idx+'U':u,idx+'a':gain,idx+'s':scale,idx+'info':diagnostic,idx+'null':np.array(n),idx+'risk':rho,idx+'task':tt}


def fit85(a,r,w):
    x,z=map(np.vstack,zip(*(vec(w[i:i+64])for i in range(0,len(w),64))))
    strata=[np.flatnonzero((a.y==y)&(a.run==k))for k in np.unique(a.run)for y in range(4)]
    rng=np.random.default_rng([r,8553])
    perms=np.tile(a.s,(199,1))
    for p in perms:
        for ix in strata:p[ix]=rng.permutation(a.s[ix])
    opts=dict(mu=x.mean(0),lowmu=z.mean(0))
    for arr,i in [(x@M0.T,'g'),(x@M1.T,'r'),(z,'l')]:
        opts.update(calc(arr,a,perms,i))


    return NS(**opts)
def rnd(d,j,r,n):
    # Distinct streams, shared training trials identical for Zhou day 1
    src='12' if j==0 and d in ['12','14','17'] else d
    return np.random.default_rng([r,850111,j,*src.encode()]).standard_normal((n,NC))
def disp(x,c,z):
    mu=x-c.mu
    delta=np.zeros_like(x)
    for U,weight,scale,mat,g in [(c.gU,c.ga,c.gs,M0,z[:,:1]),(c.rU,c.ra,c.rs,M1,z[:,1:])]:
        if len(U):
            D=U@mat
            coord=mu@D.T
            delta+=((g[:,:len(U)]*scale-coord)*weight)@D
    return delta
def lf85(F,c,nw):
    if not len(c.lU):return F,np.zeros((len(F),3))
    b=F.reshape(len(F),-1);unit=b/abs(b).clip(1e-14)
    L=c.lU
    x=(np.column_stack([unit.real,unit.imag])-c.lowmu)@L.T
    J=L[None,:,(7*NC):]*unit[:,None].real-L[None,:,:(7*NC)]*unit[:,None].imag
    P=abs(b)**2
    M=J/(P+.05*P.mean(1,keepdims=True))[:,None]
    rhs=-c.la*x
    v=np.linalg.solve(M@J.swapaxes(1,2),rhs[...,None])
    angle=(M.swapaxes(1,2)@v)[...,0]
    err=norm((J@angle[...,None])[...,0]-rhs)
    cap=np.minimum(1,np.minimum(.85/np.max(abs(angle),axis=1).clip(1e-10),.035*nw/np.sqrt(2*(P*angle**2).sum(1)).clip(1e-10)))
    for step in range(8):
        rot=np.exp(1j*cap[:,None]*angle)
        t=unit*rot
        aft=(np.column_stack([t.real,t.imag])-c.lowmu)@L.T
        ok=norm(aft)<=norm(x)+1e-10
        if ok.all():break
        cap[~ok]*=.5
    rot[~ok]=1;cap[~ok]=0
    return (b*rot).reshape(F.shape),np.column_stack([cap,err,norm(x)])
def amp(b,delta,nw):
    p=power(b)
    def ok(t):
        return np.sqrt((p*np.expm1(.5*t[:,None]*delta)**2).sum(1))<=.044*nw
    a=np.ones(len(p));ix=~ok(a)
    if ix.any():
        l=np.zeros(len(p))
        for _ in range(26):
            mid=(a+l)/2
            g=ok(mid)
            a=np.where(g,a,mid);l=np.where(g,mid,l)
        a[ix]=l[ix]
    return b*np.exp(.5*a[:,None,None]*delta[:,:,None]),a
def primary85(w,c,c84,noise):
    x=np.asarray(w,float);z=spec(x);nw=norm(x)
    b=z[...,13:30].reshape(len(w),NC,51)
    r=np.log(power(b).clip(1e-20))
    delta=disp(r,c,noise)
    phase,ps=bst(b,c84,nw)
    both,cap=amp(phase,delta,nw)
    l=z[:,:,0,1:8].copy()
    low,stat=lf85(l,c,nw)
    z[...,13:30]=both.reshape(-1,NC,3,17)
    z[:,:,0,1:8]=low
    y=fft.irfft(z,n=250,norm='ortho').reshape(w.shape)
    change=norm(y-x)/nw
    assert change.max()<=.10 and np.isfinite(y).all()
    err=norm(np.log(power(both))-r-cap[:,None]*delta)
    assert err.max()<1e-6
    stats=np.column_stack([change,cap,err,np.sqrt(2)*norm(abs(both-phase))/nw,np.sqrt(2)*norm(abs(low-l))/nw,stat,ps])
    return np.ascontiguousarray(y,dtype='f4'),stats


def uvec(z):return z/abs(z).clip(1.e-12)
def edge(U):
    H=(U@U.conj().swapaxes(1,2))[:,I,J]/U.shape[2]
    return np.column_stack([H.real,H.imag])
def low(z):
    return np.concatenate([z[...,1:4].reshape(-1,NC,9),z[...,4:8].reshape(-1,NC,12)],2)


def feat(u):return np.column_stack([edge(u[:,:,:9]),edge(u[:,:,9:])])
def centerpair(F,s,y):
    t,i,e,mu=fx(F,s,y)
    return np.vstack([i/3,e/6])
def fit87(F,a):
    mu=F.mean(0); sd=F.std(0).clip(1.e-6)
    X=(F-mu)/sd
    t,i,e,_=fx(X,a.s,a.y)
    T=orth(invsolve(np.vstack([i/3,e/6]),t))
    assert T.shape==(3,(4*NE))
    # A global synchronization contrast and dominant real covariance directions per band
    B=np.zeros((12,(4*NE)))
    for k in [0,1]:
        ix=slice((2*NE)*k,(2*NE)*k+NE)
        U=X[:,ix];u=U-U.mean(1,keepdims=True)
        val,vec=topgram(u,5)
        B[6*k,ix]=1/np.sqrt(NE);B[6*k+1:6*k+6,ix]=vec.T[::-1]
    base=np.linalg.qr((B-(B@T.T)@T).T)[0].T
    V=np.vstack([base,T])
    def on(mask):
        M=centerpair(X[mask],a.s[mask],a.y[mask])
        return M-(M@V.T)@V
    P=on(a.run<=3);R=on(a.run>3)
    # symmetric pair sum, use the most repeatable combinations of contrasts
    H=(P@R.T+R@P.T)*.5
    val,U=eigh(H);v=val[::-1][:8]
    A=U.T[::-1][:8]@(P+R)
    assert v.min()>0 and np.linalg.matrix_rank(A)==8
    ID=np.linalg.qr(A.T)[0].T
    Q=np.vstack([base,ID,T])
    assert abs(Q@Q.T-np.eye(23)).max()<1e-6
    S=X@Q.T
    st=np.std(S,axis=0).clip(1.e-6)
    Ch=np.linalg.cholesky(S[:,:20].T@S[:,:20]/len(X)+1.e-7*np.eye(20))
    return dict(mu=mu,sd=sd,Q=Q,Ch=Ch,st=st,v=v)


def conf87(data):
    U=data['Q']/data['sd']
    B=[]
    for k in [0,(2*NE)]:
        W=U[:,k:k+NE]+1j*U[:,k+NE:k+(2*NE)]
        Y=np.zeros((23,NC,NC),complex)
        Y[:,I,J]=W;Y[:,J,I]=W.conj()
        B.append(Y.reshape(23*NC,NC))
    return NS(**data,B=B)


def stream87(d,r,j,n,stream=0):
    src='12' if j==0 and d in ('12','14','17')else d
    return np.random.default_rng([r,871037,j,*src.encode(),stream])
def code(u,c):return ((feat(u)-c.mu)/c.sd)@c.Q.T
def jac(u,c):
    def half(U,B):
        v=(B@U).reshape(len(U),23,NC,U.shape[-1])
        return (v*U[:,None].conj()).imag/U.shape[-1]
    return np.concatenate([half(u[:,:,:9],c.B[0]),half(u[:,:,9:],c.B[1])],-1).reshape(len(u),23,-1)
def project(u,c,weight,rhs):
    Jx=jac(u,c)
    M=Jx/weight[:,None,:]
    sol=np.linalg.solve(M@Jx.swapaxes(1,2),rhs[...,None])
    dt=(M.swapaxes(1,2)@sol)[:,:,0]
    err=norm((Jx@dt[...,None])[...,0]-rhs)
    return dt.reshape(u.shape),err
def put(z,q):
    z[...,1:4]=q[:,:,:9].reshape(-1,NC,3,3)
    z[...,4:8]=q[:,:,9:].reshape(-1,NC,3,4)
    return fft.irfft(z,n=250,norm='ortho').reshape(-1,NC,750)
def optimize(B,c,nw,noise):
    u=uvec(B);P=abs(B)**2
    orig=code(u,c)
    target=orig.copy()
    target[:,:20]=.10*orig[:,:20]+.55*noise@c.Ch.T
    W=P.reshape(len(P),-1)
    W=W+.045*W.mean(1,keepdims=True)
    err=np.zeros(len(B));angle=np.zeros_like(P)
    def obj(z,ref=target):
        diff=(z-ref)/c.st
        return (diff[:,:20]**2).sum(1)+12*(diff[:,20:]**2).sum(1)
    last=orig.copy();before=obj(orig)
    for it in range(3):
        delta,res=project(u*np.exp(1j*angle),c,W,target-last)
        err=np.maximum(res,err)
        # Enforce the exact waveform budget by an upper bound from the weighted phase length
        cand=(angle+delta).clip(-1.55,1.55)
        lim=np.minimum(1,.0998*nw/np.sqrt((2*P*cand**2).sum((1,2))).clip(1.e-12))
        cand*=lim[:,None,None]
        val=code(u*np.exp(1j*cand),c)
        ok=obj(val)<obj(last)
        if (~ok).any():
            short=(angle[~ok]+cand[~ok])/2
            tmp=code(u[~ok]*np.exp(1j*short),c)
            yes=obj(tmp,target[~ok])<obj(last[~ok],target[~ok])
            idx=np.flatnonzero(~ok)[yes]
            cand[idx]=short[yes];val[idx]=tmp[yes];ok[idx]=True
        last[ok]=val[ok];angle[ok]=cand[ok]
    assert np.max(err)<1.e-6
    return B*np.exp(1j*angle),np.column_stack([before,obj(last),err,norm((last[:,20:]-orig[:,20:])/c.st[20:]),norm((last[:,:20]-orig[:,:20])/c.st[:20]),np.max(abs(angle),axis=(1,2))])
def step87(w,c,noise):
    z=spec(w);x=low(z);nw=norm(w.astype(float))
    new,stats=optimize(x,c,nw,noise)
    y=np.ascontiguousarray(put(z,new),dtype='f4')
    change=norm(y.astype(float)-w)/nw
    assert change.max()<.1 and np.isfinite(y).all()
    return y,np.column_stack([change,stats])


def early(d,r):
    p=out98(d);setup(d)
    w,V=work64(d,r)
    a=labs(d)[0];x=w[0]
    X=batch98(lambda u:beta(spec(u)[...,13:30].reshape(-1,NC,51)),x)
    c84=fit84(a,X,cal83(X,a));del X
    print('64/84',d,r,time.ctime(),flush=True)
    c85=fit85(a,r,x)
    q=[]
    for j,v in enumerate(w):
        noise=rnd(d,j,r,len(v));B=[]
        for i in range(0,len(v),18):B.append(primary85(v[i:i+18],c85,c84,noise[i:i+18])[0])
        q.append(np.vstack(B))
    del x,w,B
    print('85',d,r,time.ctime(),flush=True)
    F=batch98(lambda t:feat(uvec(low(spec(t)))),q[0])
    cc=fit87(F,a);c87=conf87(cc)
    np.savez(p/f'early{r}.npz',V=V,**{'p84_'+k:z for k,z in vars(c84).items()},**{'p85_'+k:z for k,z in vars(c85).items()},**{'p87_'+k:z for k,z in cc.items()})
    result=[]
    for j,z in enumerate(q):
        noise=stream87(d,r,j,len(z)).standard_normal((len(z),20))
        ans=np.vstack([step87(z[i:i+24],c87,noise[i:i+24])[0]for i in range(0,len(z),24)])
        assert np.isfinite(ans).all()
        result.append(ans)
    print('87',d,r,time.ctime(),flush=True)
    return result,V[0]


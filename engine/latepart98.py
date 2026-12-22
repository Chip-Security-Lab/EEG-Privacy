from early98 import *
from scipy.special import softmax,expit,logsumexp
from scipy.optimize import minimize,linprog
from scipy.linalg import solve
import early98 as prev98
ep.h4=helmert(4)
codebook=ep.h4.T/np.sqrt(.75)
def select98(d):
    global NC,NE,NN,I,J
    prev98.setup(d);NC=ch(d);NE=NC*(NC-1)//2;NN=NC*2-1;I,J=np.triu_indices(NC,1)
def five(w):
    z=spec(w);out=[]
    for l,h in ((1,4),(4,8),(8,13),(13,30),(30,46)):
        b=z[...,l:h].reshape(len(w),NC,-1)
        x=np.concatenate([b.real,b.imag],axis=2)
        p=np.sum(x*x,axis=2).clip(1e-18)
        e=np.log(p);e-=e.mean(1,keepdims=True)
        u=x/np.sqrt(p[:,:,None])
        out.extend([e,(u@u.transpose(0,2,1))[:,I,J]])
    return np.hstack(out).astype('f4').astype('f8')

def des(x,f,mu,sd):
    b=((x-mu)/sd).clip(-4,4)/np.sqrt(x.shape[1])
    p=softmax(f/.65,axis=1)-.25
    return np.column_stack([b,.55*(b[:,:,None]*p[:,None,:]).reshape(len(b),-1)])
def fit(x,f,s,y,run):
    n=len(y);mu=x.mean(0);sd=x.std(0).clip(1e-6)
    A=des(x,f,mu,sd)
    op=np.eye(36)[4*s+y].T
    op/=op.sum(1,keepdims=True)
    Y=op.reshape(9,4,n).mean(0)
    T=orth(Y@A)
    # project off the measured public class averages, preserving them in expectation before clipping
    A-=(A@T.T)@T
    B=op-np.tile(Y,(9,1))
    # block-wise offsets, corrected for the true class mix in the block
    R=np.eye(54)[6*s+run.astype(int)-1].T
    R=R[R.sum(1)>0];R/=R.sum(1,keepdims=True)
    R=R-(R@np.eye(4)[y])@Y
    P=softmax(f/.48,axis=1)
    D=np.vstack([.78*B/6,R/np.sqrt(len(R))])
    Z=D@A
    # solve ridge over observed contrast span, plus trial-energy shrinkage
    U=orth(Z)
    V=A@U.T;M=D@V
    W=U.T@np.linalg.solve(M.T@M+.14*(V.T@V)/n+.020*np.eye(len(U)),M.T@(D@P))
    assert abs(Y@(A@W)).max()<1.e-7 and abs(Y@(des(x,f,mu,sd)@W)).max()<1.e-7
    return dict(mu=mu,sd=sd,W=W)
def apply(x,f,conf):
    P=softmax(f/.48,axis=1)
    delta=des(x,f,conf['mu'],conf['sd'])@conf['W']
    u=delta-delta.mean(1,keepdims=True)
    return P-u*np.minimum(1,.225/np.linalg.norm(u,axis=1,keepdims=True).clip(1.e-12))

def raw89(w):
    z=spec(w);out=[]
    for l,h in ((8,13),(13,30)):
        f=z[...,l:h];b=f.reshape(len(w),NC,-1)
        e=np.log((abs(f)**2).sum(-1).clip(1.e-18))
        e=e-e.mean(1,keepdims=True)
        u=b/np.linalg.norm(b,axis=2,keepdims=True).clip(1.e-14)
        a=(u@u.conj().swapaxes(1,2)).real[:,I,J]
        out.extend([e.reshape(len(w),-1),a])
    return np.hstack(out)

def design(q):
    return np.column_stack([np.ones(len(q)),q[:,:3],np.eye(4)[q.argmax(1),:3],(q*q)])
def auxfit(x,q,y):
    mu=x.mean(0);sd=x.std(0).clip(1e-6)
    a=((x-mu)/sd).clip(-5,5)
    B=design(q);P=np.linalg.pinv(B,rcond=1.e-8)
    R=P@a;X=a-B@R
    Y=np.eye(4)[y];Y=Y-B@(P@Y)
    if len(a)<X.shape[1]:
        W=X.T@solve(X@X.T+.75*len(a)*np.eye(len(a)),Y,assume_a='pos')
    else:W=solve(X.T@X+.75*len(a)*np.eye(a.shape[1]),X.T@Y,assume_a='pos')
    assert np.max(abs(B.T@X@W))/len(x)<1.e-7
    return mu,sd,R,W
def aux(m,x,q):
    mu,sd,R,W=m
    return (((x-mu)/sd).clip(-5,5)-design(q)@R)@W
def oof(x,q,y,block):
    a=np.zeros_like(q,dtype=float)
    for h in np.unique(block):
        g=block!=h
        a[~g]=aux(auxfit(x[g],q[g],y[g]),x[~g],q[~g])
    return a
def inputs(f,q,u):
    n=len(f);rows=np.arange(n)
    i=np.argsort(-q,axis=1);a,b=i[:,:2].T
    top=q[rows,a];other=q[rows,b];p=softmax(f/.6,axis=1)
    entropy=-(p*np.log(p.clip(1.e-12))).sum(1)
    t=np.column_stack([top,top-other,f[rows,a]-f[rows,b],entropy,u[rows,a],u[rows,a]-u[rows,b],u[rows,a]-np.max(np.where(np.eye(4)[a]>0,-np.inf,u),1)])
    alt=np.stack([f-f.mean(1,keepdims=True),q-q.mean(1,keepdims=True),u],axis=2)
    return t,alt
def trainheads(f,q,u,y):
    t,alt=inputs(f,q,u);m=t.mean(0);s=t.std(0).clip(1e-6)
    X=np.column_stack([np.ones(len(t)),((t-m)/s).clip(-5,5)])
    c=q.argmax(1);Y=(c==y).astype(float)
    def loss(w):
        z=X@w;reg=8.*w;reg[0]=0
        return np.logaddexp(0,z).sum()-Y@z+.5*reg@w,X.T@(expit(z)-Y)+reg
    pass1=minimize(loss,np.zeros(X.shape[1]),method='L-BFGS-B',jac=True)
    assert pass1.success
    scale=alt.std((0,1)).clip(1.e-6);ix=c!=y
    F=(alt[ix]/scale).clip(-6,6);mask=np.eye(4)[c[ix]];hot=np.eye(4)[y[ix]]
    def other(w):
        s=F@w-1.e5*mask
        return logsumexp(s,axis=1).sum()-(hot*s).sum()+4.*w@w, np.einsum('nk,nkj->j',softmax(s,axis=1)-hot,F)+8.*w
    pass2=minimize(other,np.zeros(3),method='L-BFGS-B',jac=True)
    assert pass2.success
    return m,s,pass1.x,scale,pass2.x
def predict(param,f,q,u):
    m,s,w,scale,h=param
    t,alt=inputs(f,q,u)
    X=np.column_stack([np.ones(len(t)),((t-m)/s).clip(-5,5)])
    rel=expit(X@w);c=q.argmax(1)
    hot=np.eye(4)[c]
    altp=softmax((alt/scale).clip(-6,6)@h-1.e5*hot,axis=1)
    return rel[:,None]*hot+(1-rel[:,None])*altp


def calibrate98(d):
    p=out98(d);a,b=src98(d)
    if (p/'front98.npz').exists():return dict(np.load(p/'front98.npz'))
    f0=np.load(p/'scores.npy');f=f0[:len(a.y)];F=f0[len(a.y):]
    x=batch98(five,a.w);q=np.zeros_like(f)
    for h in range(1,7):
        ix=a.run!=h
        cv=fit(x[ix],f[ix],a.s[ix],a.y[ix],a.run[ix])
        q[~ix]=apply(x[~ix],f[~ix],cv)
    c=fit(x,f,a.s,a.y,a.run)
    Q=apply(batch98(five,b.w),F,c)
    del x,cv
    print('88',d,time.ctime(),flush=True)
    x=batch98(raw89,a.w)
    q=q.astype(float);f=f.astype(float)
    O=np.zeros_like(q);P=np.zeros_like(q);U=np.zeros_like(q)
    # outer calibration holds the complete block out of both new stages, inner blocks create auxiliary predictions
    for h in range(1,7):
        g=a.run!=h
        u=oof(x[g],q[g],a.y[g],a.run[g])
        U[~g]=aux(auxfit(x[g],q[g],a.y[g]),x[~g],q[~g])
        O[~g]=predict(trainheads(f[g],q[g],u,a.y[g]),f[~g],q[~g],U[~g])
        P[~g]=predict(trainheads(f[g],q[g],0*u,a.y[g]),f[~g],q[~g],0*U[~g])


    m=auxfit(x,q,a.y);h=trainheads(f,q,U,a.y)
    X=batch98(raw89,b.w);uu=aux(m,X,Q);z=predict(h,F,Q,uu)
    conf=dict(trainq=q,testq=Q,trainp=O,testp=z,**{'a'+str(i):v for i,v in enumerate(m)},**{'h'+str(i):v for i,v in enumerate(h)},**c)
    np.savez(p/'front98.npz',**conf)
    print('89',d,time.ctime(),flush=True)
    return conf
def lowrep(b):
    x,y=b[:,:,:9],b[:,:,9:]
    s=[uvec(x),uvec(y),x/np.linalg.norm(x,axis=2,keepdims=True).clip(1.e-12)*3,y/np.linalg.norm(y,axis=2,keepdims=True).clip(1.e-12)*np.sqrt(12)]
    return s,np.hstack([edge(u) for u in s])
def linmap(W):
    A=[]
    for j in range(0,(8*NE),(2*NE)):
        v=W[:,j:j+NE]+1j*W[:,j+NE:j+(2*NE)]
        M=np.zeros((len(W),NC,NC),complex)
        M[:,I,J]=v;M[:,J,I]=v.conj()
        A.append(M.reshape(-1,NC))
    return np.stack(A)
def learnlow(F,a):
    mu=F.mean(0);sd=F.std(0).clip(1.e-6);X=(F-mu)/sd
    T=orth(fx(X,a.s,a.y)[0])
    assert len(T)==3
    # training-half contrasts, remove common task subspace
    def contrast(m):
        v=centerpair(X[m],a.s[m],a.y[m])
        return v-(v@T.T)@T
    L=contrast(a.run<=3);R=contrast(a.run>3)
    e,U=eigh((L@R.T+R@L.T)*.5)
    P=orth(U.T[::-1][:10]@(L+R))
    # spontaneous modes of high variance in weighted correlations, orthogonalized
    L=X[:,(4*NE):]
    _,v=topgram(L,16-len(P))
    A=np.hstack([np.zeros((v.shape[1],(4*NE))),v.T])
    C=np.vstack([T,P])
    Q=np.vstack([P,orth(A-(A@C.T)@C),T])
    assert len(Q)==19,(P.shape,T.shape,A.shape,Q.shape,v.shape,e[:10])
    W=(Q/sd)/((X@Q.T).std(0).clip(.001)[:,None])
    return dict(lowmu=mu,W=W,eigen=e[::-1][:10])


def lowstep(b,nw,zeta,c):
    u,x=lowrep(b)
    v=(x-c.lowmu)@c.W.T
    rhs=np.concatenate([-.85*v[:,:16]+.30*zeta,np.zeros_like(v[:,16:])],axis=1)
    def jac(u,M):
        y=(M@u).reshape(len(u),19,NC,-1)
        return (y*u[:,None].conj()).imag/u.shape[-1]
    J=np.concatenate([jac(u[k],c.M[k])+jac(u[k+2],c.M[k+2]) for k in (0,1)],axis=3).reshape(len(b),19,-1)
    P=abs(b)**2;D=P.reshape(len(b),-1);D=D+.035*D.mean(1,keepdims=True)
    Y=J/D[:,None,:];dt=(Y.transpose(0,2,1)@np.linalg.solve(Y@J.transpose(0,2,1),rhs[...,None]))[...,0]
    err=np.max(abs((J@dt[...,None])[...,0]-rhs),axis=1)
    phi=dt.reshape(b.shape)
    s=np.minimum(1.,np.minimum(.052*nw/np.sqrt((2*P*phi**2).sum((1,2))).clip(1.e-15),1.4/abs(dt).max(1).clip(1.e-15)))
    cur=phi*s[:,None,None]
    def calc(cur):
        n=b*np.exp(1j*cur);out=(lowrep(n)[1]-c.lowmu)@c.W.T
        diff=out-v-rhs
        return n,out,np.sum(diff[:,:16]**2,1)+8*np.sum(diff[:,16:]**2,1)
    orig=(rhs**2).sum(1)
    y,t,value=calc(cur)
    for i in range(3):
        fail=value>=orig
        if not fail.any():break
        s[fail]*=.5;cur=phi*s[:,None,None];y,t,value=calc(cur)
    fail=value>=orig
    y[fail]=b[fail];t[fail]=v[fail];s[fail]=0;value[fail]=orig[fail]
    inc=np.sqrt(2)*norm(abs(y-b))/nw
    return y,np.column_stack([inc,err,s,orig,value,norm(v[:,:16]),norm(t[:,:16]),norm(t[:,16:]-v[:,16:]),np.max(abs(abs(y)-abs(b)),axis=(1,2))/nw])
def aim91(q,post):
    win=q.argmax(1)
    R=post[np.arange(len(q)),win]
    h=(.80*q+.20*post)@codebook
    t=(6.4+1.2*R)[:,None]*h/np.sqrt((h*h).sum(1,keepdims=True)+.0324)
    return t,R
def op91(x,nw,u,c,ctrl=False):
    t=u[:,2:5] if ctrl else u[:,2:5]+u[:,5:8]
    z=(x-c.mu)@c.V.T
    amp=np.exp(x/2);size=norm(amp)
    w=np.exp(.5*(x+(t-z)@c.V))
    w*=((size+np.clip(.49*nw-size,0,.045*nw))/norm(w))[:,None]
    cost=norm(w-amp)/nw
    scale=np.minimum(1.,.085/cost.clip(1.e-12))
    gain=1.+scale[:,None]*(w/amp-1.)
    actual=z+2*np.log(gain)@c.V.T
    return gain,actual,scale,cost
def split92(z,c):
    d=codebook[c];rho=(z*d).sum(1);e=z-rho[:,None]*d
    return rho,e
def op92(x,nw,u,c,ctrl=False):
    g0,ref,sc0,cost0=op91(x,nw,u,c,True)
    group=u[:,0].astype(int);d=codebook[group]
    rho,e=split92(ref,group)
    _,eps=split92(u[:,6:9],group)
    m,s,b=c.scales
    kr=.30;ke=0. if ctrl else .30
    axial=m+kr*(rho-m)+np.sqrt(1-kr**2)*s*u[:,5]
    perp=ke*e+np.sqrt(1-ke**2)*b*eps
    target=d*axial[:,None]+perp
    z0=(x-c.mu)@c.V.T
    a=np.exp(.5*x);w=a*np.exp(.5*((target-z0)@c.V))
    w/=norm(w)[:,None]
    # feasible beta vector on this ray. If outside, project nearest point onto the budget ball.
    rad=.085*nw
    alpha=(a*w).sum(1)
    h=norm(a-alpha[:,None]*w)
    delta=np.sqrt(np.maximum(0.,(rad-h)*(rad+h)))
    want=norm(a*g0)
    L=np.clip(want,alpha-delta,alpha+delta)
    b0=w*L[:,None];cost=norm(b0-a)/nw
    scale=np.minimum(1.,.085/cost.clip(1.e-15))
    gain=1.+scale[:,None]*(b0/a-1.)
    actual=z0+2*np.log(gain)@c.V.T
    assert gain.min()>0 and np.max(abs(actual-target)[h<=rad],initial=0)<1e-5
    return gain,actual,scale,cost,ref,target,h/nw
def step92(w,u,c,control=False):
    z=spec(w);b=z[...,13:30].reshape(len(w),NC,51)
    nw=norm(w.astype(float));x=np.log(power(b))
    g,out,scale,cost,ref,target,dist=op92(x,nw,u,c,control)
    z[...,13:30]=(b*g[:,:,None]).reshape(-1,NC,3,17)
    t,L=lowstep(low(z),nw,u[:,9:],c)
    y=np.ascontiguousarray(put(z,t),dtype='f4')
    if control:return y
    change=norm(y.astype(float)-w)/nw
    assert change.max()<.1 and np.max(abs(change-np.hypot(scale*cost,L[:,0])))<1.e-6 and np.isfinite(y).all()
    v=(x-c.mu)@c.V.T;d=codebook[u[:,0].astype(int)]
    off=op92(x,nw,u,c,True)[1]
    tag=(out@codebook.T).argmax(1)
    diag=np.column_stack([change,tag,u[:,1],scale,u[:,0],cost,scale*cost,norm(out-target),((out-v)*d).sum(1),out,off,v,norm(out-ref),norm(out),np.sum(out*d,1),L,ref,target,dist])
    return y,diag

bands94=[(1,4),(4,8),(8,13),(13,30),(30,46),(46,125)]
bn94=['δ','θ','α','β','γ','46–124 Hz']
rank94=[12,12,8,8,8,8]
def matrix94(Z,i):
    l,h=bands94[i];return Z[...,l:h].reshape(len(Z),NC,-1)
def observations(B,i):
    U=B/np.abs(B).clip(1e-14);h=U.mean(2)
    pairs=[U]
    if i<2:pairs.append(B/np.linalg.norm(B,axis=2,keepdims=True).clip(1e-14)*np.sqrt(B.shape[2]))
    return np.column_stack([*[edge(u) for u in pairs],h.real,h.imag]),pairs
def features94(w):
    z=spec(w)
    return [observations(matrix94(z,i),i)[0] for i in range(6)]
def collect94(x):
    return [np.vstack(a)for a in zip(*(features94(x[j:j+96])for j in range(0,len(x),96)))]
def effects(X,s,y):
    H=np.eye(36)[s*4+y].T;counts=H.sum(1,keepdims=True);assert counts.min()>0
    M=((H/counts)@X).reshape(9,4,-1)
    overall=M.mean((0,1));T=M.mean(0)-overall
    S=M.mean(1)-overall;A=M-overall-T[None,:,:]-S[:,None,:]
    return T,S,A.reshape(36,-1)

def edges96(i):
    P=np.eye(NC);A=P[I]+P[J];B=(P[I]-P[J])@helmert(NC).T
    D=np.block([[A,np.zeros_like(B)],[np.zeros_like(A),B]])
    return np.vstack([D]* (2 if i<2 else 1)+[np.zeros(((2*NC),NN))])
def learn96(X,s,y,i):
    m=X.mean(0);sd=X.std(0).clip(1.e-5);Z=(X-m)/sd
    T=effects(Z,s,y)[0]
    Q=np.linalg.svd(T,full_matrices=False)[2][:3]
    D=edges96(i);V=D-Q.T@(Q@D)
    U,H=np.linalg.qr(V,mode='reduced')
    assert abs(Q@U).max()<1e-8 and np.linalg.matrix_rank(H)==NN
    r=(Z@U).std(0).clip(.04)
    return m,sd,Q,U,H,r
def fields96(raw):
    return [np.asarray(t,dtype=float)for t in collect94(raw)]
def desc96(F,A):
    return np.column_stack([(((v-m)/sd)@U/r).clip(-4,4)for v,(m,sd,Q,U,H,r)in zip(F,A)])
def base96(f,q):
    return .72*(f-f.mean(1,keepdims=True))+.28*3.0*(q-q.mean(1,keepdims=True))
def calibrate96(F,t,f,q):
    A=[learn96(x,t.s,t.y,i)for i,x in enumerate(F)]
    Z=desc96(F,A)
    # last centering removes the motion means again after winsorizing
    m=Z.mean(0);T=effects(Z,t.s,t.y)[0]
    Q=np.linalg.svd(T,full_matrices=False)[2][:3]
    X=Z-m;X-=X@Q.T@Q
    B=base96(f,q);base=B.mean(0);scale=B.std().clip(.15)
    B=(B-base)/scale
    Y=np.eye(4)[t.y];L=Y.T/Y.sum(0)[:,None]
    def residual(x):return x-Y@(L@x)
    R=residual(X);V=residual(B)
    J0=np.eye(54)[t.s*6+t.run.astype(int)-1].T
    J0=J0[J0.sum(1)>0];J0/=J0.sum(1)[:,None]
    K=J0@R;G=J0@V
    p=R.shape[1]
    W=np.linalg.solve(R.T@R/len(R)+1.4*K.T@K/len(K)+1.0*np.eye(p),R.T@V/len(V)+1.4*K.T@G/len(K))
    W-=Q.T@(Q@W)
    assert abs(T@W).max()<1e-6
    return A,(m,base,scale,W)
def values96(F,A,coef,f,q):
    m,b,s,W=coef
    bias=(desc96(F,A)-m)@W
    v=(base96(f,q)-b)/s
    return v,bias
def calibrator96(F,a,f,q):
    # fixed grid, select using out-of-block estimated released label on training records
    V=np.zeros_like(f,dtype=float);B=V.copy()
    for fold in (0,1,2):
        mask=(a.run-1)%3!=fold
        t=NS(**{n:getattr(a,n)[mask]for n in ('s','run','y')})
        A,c=calibrate96([x[mask]for x in F],t,f[mask],q[mask])
        idx=~mask
        V[idx],B[idx]=values96([x[idx]for x in F],A,c,f[idx],q[idx])
    L=np.eye(36)[4*a.s+a.y].T;L/=L.sum(1)[:,None]
    R=np.eye(54)[6*a.s+a.run.astype(int)-1].T;R=R[R.sum(1)>0];R/=R.sum(1)[:,None]
    Y=np.eye(4)[a.y]
    def evalp(p):
        G=(L@p).reshape(9,4,4);marg=G.mean(1)
        perf=(p*Y).sum()/len(p)
        bayes=marg.max(0).sum()/9
        block=R@(p-Y@G.mean(0))
        return np.array([perf,bayes,np.mean((G-G.mean(0))**2),np.mean(block**2)])
    orig=evalp(np.eye(4)[q.argmax(1)])
    options=[]
    for g in [.45,.8,1.15,1.5]:
        for tau in [.18,.32,.48,.65]:
            p=softmax((V-g*B)/tau,axis=1)
            acc,id0,h,b=evalp(p)
            loss=acc-2.1*max(0.,id0-.127)-1.8*h-1.9*b-5*max(0.,orig[0]-.021-acc)
            options.append([g,tau,acc,id0,h,b,loss])
    cand=np.array(options)
    t=cand[:,6].argmax()
    A,c=calibrate96(F,a,f,q)
    return A,c,cand[t,:2],cand,orig

def random96(d,r,j,n):
    src='12' if j==0 and d in ('12','14','17')else d
    rng=np.random.default_rng([96128,r,j,*src.encode()])
    return np.c_[rng.random(n),rng.standard_normal((n,NN*6))]


def grad96(W,pairs):
    # W contains one or more per-sample linear functionals of phase features
    N,R,_=W.shape;J0=0.
    for b,U in enumerate(pairs):
        j=b*(2*NE)
        A=np.zeros((N,R,NC,NC),complex)
        Z=W[:,:,j:j+NE]+1j*W[:,:,j+NE:j+(2*NE)]
        A[:,:,I,J]=Z;A[:,:,J,I]=Z.conj()
        M=A@U[:,None]
        if b==0:M+= (W[:,:,-(2*NC):-NC]+1j*W[:,:,-NC:])[:,:,:,None]
        J0=J0+(M*U[:,None].conj()).imag/U.shape[2]
    return J0.reshape(N,R,-1)
def rotate96(B,i,conf,xi):
    m,s,Q,U,H,r=conf
    F,pairs=observations(B,i);Z=(F-m)/s
    v=Z@U
    h=.84*v-.59*xi*r
    direction=h/norm(h)[:,None]
    W=np.concatenate([(direction@U.T)[:,None],np.broadcast_to(Q,(len(B),*Q.shape))],1)/s
    J0=grad96(W,pairs)
    E=abs(B.reshape(len(B),-1))**2
    D=E+.04*E.mean(1,keepdims=True).clip(1.e-20)
    V=J0/D[:,None]
    rhs=np.column_stack([-norm(h),np.zeros((len(B),3))])
    K=V@J0.transpose(0,2,1)
    phi=(V.transpose(0,2,1)@np.linalg.solve(K,rhs[:,:,None]))[:,:,0]
    err=abs((J0@phi[:,:,None])[:,:,0]-rhs).max(1)
    assert err.max()<1.e-6
    cap=np.minimum(1.,1.25/abs(phi).max(1).clip(1e-12))
    # exact post-step tests for progress towards target and public task effects
    for _ in range(4):
        P=B*np.exp(1j*phi.reshape(B.shape)*cap[:,None,None])
        dz=(observations(P,i)[0]-F)/s
        bad=(norm(h+dz@U)>(1.-.30*cap)*norm(h))|(norm(dz@Q.T)>.085*cap*norm(h))
        if not bad.any():break
        cap[bad]*=.5
    cap[bad]=0.
    return (phi*cap[:,None]).reshape(B.shape),cap,err

def state97(V,B,g,cuts=None):
    D=V-g*B
    top,alt=np.argsort(-D,axis=1)[:,:2].T
    rows=np.arange(len(V));gap=D[rows,top]-D[rows,alt]
    if cuts is None:cuts=np.quantile(gap,[1/3,2/3])
    cells=6*top+2*np.searchsorted(cuts,gap)+(B[rows,top]>B[rows,alt])
    return cells,cuts
def reflect97(x,nw,u,c,want):
    gain,act,sc,cost,ref,target,h=op92(x,nw,u,c)
    head=u[:,0].astype(int);j=want
    n=codebook[head]-codebook[j]
    goal=target-.75*n*np.sum(n*target,axis=1,keepdims=True)
    a=np.exp(.5*x)
    z0=(x-c.mu)@c.V.T
    w=a*np.exp(.5*((goal-z0)@c.V))
    w/=norm(w)[:,None]
    alpha=(a*w).sum(1);dist=norm(a-alpha[:,None]*w)
    rad=.085*nw;delta=np.sqrt(((rad-dist)*(rad+dist)).clip(0))
    L=np.clip(norm(a*gain),alpha-delta,alpha+delta)
    step=w*L[:,None]-a
    scale=np.minimum(1.,rad/norm(step))
    new=1+step*scale[:,None]/a
    new[head==j]=gain[head==j]
    val=z0+2*np.log(new)@c.V.T
    choice=(val@codebook.T).argmax(1)
    original=(act@codebook.T).argmax(1)
    before=(target*codebook[head]).sum(1);after=(goal*codebook[want]).sum(1)
    assert abs(before-after).max()<1e-6 and abs(norm(target)-norm(goal)).max()<1e-6
    return new,np.column_stack([head,original,want,choice,norm(a*(new-1.))/nw,dist/nw,before,norm(target-before[:,None]*codebook[head]),norm(val-goal),scale])

def all97(x,nw,u,c):
    return np.column_stack([reflect97(x,nw,u,c,np.full(len(x),i))[1][:,3] for i in range(4)]).astype(int)
def choose97(x,nw,u,c,f,q,V,B,policy,rnd):
    g,cuts,K=policy
    rows,_=state97(V,B,g,cuts)
    prob=K[rows]
    want=(rnd[:,None]>np.cumsum(prob,1)).sum(1).clip(0,3)
    new,h=reflect97(x,nw,u,c,want)
    choices=all97(x,nw,u,c)
    assert np.array_equal(choices[np.arange(len(h)),want],h[:,3])
    return new,np.column_stack([h[:,:2],V.argmax(1),(V-g*B).argmax(1),h[:,2:4],norm(B),h[:,4:6],prob,V,B,h[:,6:],rows,choices])

def step97(raw,w,o,c,A,F,coef,policy,f,q,u,rnd,phase=True):
    V,B=values96(features94(raw),A,coef,f,q)
    z=spec(w);Z=spec(o);nw=norm(o.astype(float))
    X=np.log(power(matrix94(Z,3)))
    gain,stat=choose97(X,nw,u,c,f,q,V,B,policy,rnd[:,0])
    beta=Z[...,13:30]*gain[:,:,None,None]
    dphi=np.zeros(z.shape);logs=[]
    for i,(l,h)in enumerate(bands94):
        if not phase:break
        dt,cap,err=rotate96(matrix94(z,i),i,F[i],rnd[:,1+NN*i:1+NN*(i+1)])
        dphi[...,l:h]=dt.reshape(len(z),NC,3,-1)
        logs.extend([cap,err])
    z[...,13:30]=beta
    base=fft.irfft(z,n=250,norm='ortho').reshape(w.shape)
    bcost=norm(base-o)/nw
    assert bcost.max()<.1
    if not phase:return base.astype('f4'),stat
    tau=np.minimum(1.,.07*nw/(np.sqrt(2)*norm(abs(z)*dphi)).clip(1e-15))
    y=base.copy();active=np.ones(len(w),bool)
    for _ in range(14):
        if not active.any():break
        ix=np.flatnonzero(active)
        temp=z[ix]*np.exp(1j*dphi[ix]*tau[ix,None,None,None])
        val=fft.irfft(temp,n=250,norm='ortho').reshape(len(ix),NC,750)
        ok=norm(val-o[ix])<.099998*nw[ix]
        y[ix[ok]]=val[ok];active[ix[ok]]=False;tau[ix[~ok]]*=.75
    tau[active]=0.
    y=y.astype('f4')
    cost=norm(y.astype(float)-o)/nw;inc=norm(y.astype(float)-base)/nw
    assert cost.max()<.10 and inc.max()<.07001
    return y,np.column_stack([cost,inc,tau,*logs,stat[:,:25],bcost,norm(y.astype(float)-w)/nw,stat[:,25:]])


random97=random96
def learn97(d,r,a,V,B,g,u,o,c):
    cells,cuts=state97(V,B,g)
    choices=[]
    for t in range(0,len(o),96):
        ix=slice(t,t+96);z=spec(o[ix])
        x=np.log(power(matrix94(z,3)))
        choices.append(all97(x,norm(o[ix].astype(float)),u[ix],c))
    choices=np.vstack(choices)

    M=np.eye(4)[choices];w=np.eye(24)[cells]
    target=.55*np.eye(4)[a.y]+.45*softmax((V-g*B)/.65,axis=1)
    obj=w.T@((target[:,None,:]*M).sum(2)+.01*np.eye(4)[(V-g*B).argmax(1)])/len(o)
    obj+=1.e-7*np.eye(4)[np.arange(24)//6]
    # dim 24*4 + 3*4 + 1 slack
    A=[];b=[]
    for k,mask in enumerate([a.run>0,a.run<=3,a.run>3]):
        for s in range(9):
            ok=mask&(a.s==s)
            for i in range(4):
                h=np.zeros(109)
                h[:96]=(w[ok].T@M[ok,:,i]).ravel()/ok.sum()
                h[96+4*k+i]=-1
                A.append(h);b.append(0.)
        h=np.zeros(109);h[96+4*k:100+4*k]=1;h[-1]=-1
        A.append(h);b.append(1.20)
    eq=np.zeros((24,109));eq[:,:96]=np.repeat(np.eye(24),4,axis=1)
    opts=dict(A_ub=A,b_ub=b,A_eq=eq,b_eq=np.ones(24),method='highs')
    first=linprog(np.r_[np.zeros(108),1.],**opts)
    assert first.success
    val=linprog(np.r_[-obj.ravel(),np.zeros(13)],bounds=[(0,None)]*108+[(0,first.fun+1e-8)],**opts)
    assert val.success,val.message
    K=val.x[:96].reshape(24,4).clip(0,1);K/=K.sum(1,keepdims=True)
    P=(M*K[cells,:,None]).sum(1)
    caps=[np.stack([P[mask&(a.s==s)].mean(0)for s in range(9)]).max(0).sum()for mask in (a.run>0,a.run<=3,a.run>3)]
    assert max(caps)<=1.200001+first.fun


    np.savez(out98(d)/f'policy{r}.npz',K=K,cuts=cuts,g=g,slack=first.fun,caps=caps)
    return g,cuts,K


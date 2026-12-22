"""Original numerical kernels. Loaded by engine/core.py with the native channel count."""
def stdclip(m):
    h=m-m.mean(1,keepdims=True)
    return h/np.sqrt((h*h).mean(1,keepdims=True)+.45**2)

def compute(d,listing,diag=False):
    a,b,h,bg,v=getdata(d);fx=getbasis(d,a,b);X=Xs(d)
    outputs={};extra={}
    for ix,t,s,y,z,zs,par in parts(d):
        A,C=fit_weights(fx[ix],s,y)
        q=affinity(fx[t],A,C);z0=affinity(fx[ix],A,C)
        mix=fit_joint(X[:,ix],s,y,.1)
        f=views_from(X,mix);old=score(X[:,ix],mix)
        cell=cell_operator(s,y)
        fit={}
        stats={}
        for lam,j,cap,rg in listing:
            if lam not in fit:
                W,c=specfit(f[ix],s,y,a.run[ix],mix[0],lam)
                # Evaluate common task stability of amplitude-based branches in the source
                p=f[ix][:,[0,7,9,12,13,14,16]].mean(1)
                bb=np.array([np.mean(p[s==i].argmax(1)==y[s==i])for i in range(9)])
                # put less trust in invariant-poor branches for weak task responses in calibration
                trained=cell.reshape(36,-1)@f[ix].reshape(len(ix),-1)
                centers=trained.reshape(9,4,17,4).mean(1)
                fit[lam]=(W,c,bb,centers)
            W,c,bb,centers=fit[lam]
            if diag and len(ix)==len(a.s)and not stats:print('source',np.round(bb,2))
            if (lam,j,cap)not in stats:
                W=W.copy()
                lw=np.clip((.65-bb)/.3,0,1)**2
                stable=[5,6,8,10];unstable=[k for k in range(17)if k not in stable]
                W[:,unstable]*=(1-j*lw[:,None])
                W[:,stable]+=j*lw[:,None]*np.array([.05,.1,.05,.05])
                c=np.einsum('sk,skj->sj',W,centers)
                tr=stdclip(adaptive(f[ix],z0,W,c,cap))
                te=stdclip(adaptive(f[t],q,W,c,cap))
                stats[lam,j,cap]=(W,c,tr,te)
            W2,c2,tr,te=stats[lam,j,cap]
            coef=matched(tr,z0,s,y,ridge=rg) if rg else np.zeros((36,4))
            name=f'{lam}_{j}_{cap}_{rg}'
            outputs.setdefault(name,np.zeros_like(h))[t]=calibrate(te,q,coef)
            if len(ix)==len(a.s):extra[name]=dict(proj=A,offset=C,mix=mix,weights=W2,center=c2,coef=coef,cap=cap)
    if diag:show(d,outputs)
    return outputs,extra

from latepart98 import *
import latepart98 as lf
def input98(d,r,j,q,post):
    t,R=aim91(q,post)
    src='12' if j==0 and d in ('12','14','17')else d
    n=len(q);a=np.random.default_rng([92163,r,j,*src.encode()]).standard_normal((n,4))
    b=np.random.default_rng([900823,r,j,*src.encode()]).standard_normal((n,16))
    return np.column_stack([q.argmax(1),R,t,a,b])
def train92(d,r,o,u,a):
    p=out98(d)
    tr=o[0]
    L=batch98(lambda w:lowrep(low(spec(w)))[1],tr)
    cfg=learnlow(L,a)
    del L
    V=np.load(p/f'early{r}.npz')['V'][0]
    x=batch98(lambda w:np.log(power(matrix94(spec(w),3))),tr)
    mu=x.mean(0);c=NS(mu=mu,V=V,**cfg)
    c.M=linmap(c.W)
    nw=np.concatenate([norm(tr[t:t+64].astype(float))for t in range(0,len(tr),64)])
    target=op91(x,nw,u[0],c,True)[1]
    rho,e=split92(target,u[0][:,0].astype(int))
    c.scales=np.array([rho.mean(),rho.std(),np.sqrt(np.mean(np.sum(e*e,axis=1))/2)])
    np.savez(p/f'v92_{r}.npz',**vars(c))
    return c
def main(d):
    p=out98(d)
    if all((p/f'final{r}.json').exists()for r in SEEDS):return
    select98(d);a,b=src98(d)
    ready(p/'scores.npy')
    h=calibrate98(d)
    q=[h['trainq'],h['testq']];post=[h['trainp'],h['testp']]
    f=np.split(np.load(p/'scores.npy'),[len(a.s)])
    F=fields96(a.w);A,coef,pol,grid,orig=calibrator96(F,a,f[0],q[0])
    V,B=values96(F,A,coef,f[0],q[0]);del F
    np.savez(p/'raw96.npz',**{f'{i}_{j}':v for i,row in enumerate(A)for j,v in enumerate(row)},**{f'coef{j}':v for j,v in enumerate(coef)},pol=pol,grid=grid)
    print('96A',d,time.ctime(),flush=True)
    for r in SEEDS:
        dest=p/f'final{r}.json'
        if dest.exists():continue
        ready(p/f'ref{r}.ok')
        o=[np.load(p/f'o{r}_{j}.npy',mmap_mode='r')for j in (0,1)]
        u=[input98(d,r,j,q[j],post[j])for j in (0,1)]
        c=train92(d,r,o,u,a)
        policy=learn97(d,r,a,V,B,pol[0],u[0],o[0],c)
        def step(j,ix,phase=True):
            w=step92(o[j][ix],u[j][ix],c)[0]
            if not phase:return w
            return step97((a,b)[j].w[ix],w,o[j][ix],c,A,T,coef,policy,f[j][ix],q[j][ix],u[j][ix],noise[ix])
        tr=np.vstack([step(0,slice(i,i+24),False)for i in range(0,len(a.s),24)])
        T=[learn96(v,a.s,a.y,i)for i,v in enumerate(fields96(tr))]
        del tr
        np.savez(p/f'work{r}.npz',**{f'{i}_{j}':v for i,row in enumerate(T)for j,v in enumerate(row)})
        print('96T',d,r,time.ctime(),flush=True)
        info=[]
        for j,t in enumerate((a,b)):
            y=np.empty_like(t.w);noise=random96(d,r,j,len(y));rec=[];err=[];misc=[]
            for i in range(0,len(y),28):
                sl=slice(i,i+28);y[sl],s=step(j,sl);rec.append(s)
                z=spec(y[sl]);energy=np.log(power(matrix94(z,3)))
                tag=((energy-c.mu)@c.V.T@codebook.T).argmax(1)
                assert np.array_equal(tag,s[:,20])
                inv=fft.irfft(z,n=250,norm='ortho').reshape(y[sl].shape)
                err.extend(norm(inv-y[sl])/norm(inv))
                raw=t.w[sl].astype(float)
                misc.extend(norm(y[sl]-raw)/norm(raw))
            stats=np.vstack(rec);assert y.shape==(len(t.s),ch(d),750)and np.isfinite(y).all() and max(err)<1.e-6 and stats[:,0].max()<.1
            diff=[]
            for i in np.linspace(0,len(y)-1,5,dtype=int):
                q0=step(j,slice(i,i+1))[0].astype(float)
                diff.append((norm(q0-y[i])/norm(q0))[0])
            assert max(diff)<1e-6,diff
            np.save(p/f'v{r}_{j}.npy',y);np.save(p/f'stat{r}_{j}.npy',stats)
            info.append(dict(方向=d,保护种子=r,用途=['训练','留出'][j],输入通道=ch(d),输出通道=y.shape[1],电极对数=lf.NE,节点坐标=lf.NN,采样点数=y.shape[2],试次=len(y),最大频域往返误差=max(err),五条独立执行最大相对差=max(diff),相对原始波形平均距离=float(np.mean(misc)),相对V87最大距离=stats[:,0].max(),波形摘要=digest(y)))
            print('v97 native',d,r,j,y.shape,time.ctime(),flush=True)
        dump(dest,info)
if __name__=='__main__':main(sys.argv[1])

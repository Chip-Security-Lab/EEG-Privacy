"""V101 strong protection followed by the unchanged C decision and beta energy modulation."""
from core import *
import joint
from readout import center,logmap,readout
def make(d,r):
    k=f'{d}_{r}'
    loc=work/'waveforms'
    loc.mkdir(exist_ok=True)
    path=work/'intermediate'/d
    get=lambda i:np.load(path/f'v{r}_{i}.npy',mmap_mode='r')
    c=joint.fit(get(0),meta(d,0))
    G=c.center-c.mean
    record=dict(**vars(c))
    sigma=.95*np.pi/np.sqrt(6*51)
    with np.load(facts/f'{d}_model.npz')as scores:
        for i in (0,1):
            s=str(i)
            x=get(i)
            y,stats=joint.release(x,c,d,r,i,'stress')
            j=stats[:,1].astype(int)
            choice=scores['h'+s].argmax(1)
            record['inputsha'+s]=sha(x)
            record['basesha'+s]=sha(y)
            record['v'+s]=stats
            xi=center(np.random.default_rng(np.random.SeedSequence([1210517,*d.encode(),r,i])).normal(size=(len(x),x.shape[1])))*sigma
            for pos in range(0,len(x),48):
                a=slice(pos,pos+48)
                z=spec(y[a].astype('f8'))
                bz=z[...,13:30]*np.exp(-.5*G[j[a]])[:,:,None,None]
                corr=xi[a]-logmap(bz,c)
                z[...,13:30]=bz*np.exp(.5*(G[choice[a]]+corr))[:,:,None,None]
                y[a]=inv(z)
            assert np.isfinite(y).all()
            record['ctrlsha'+s]=sha(y)
            keep=meta(d,i).run>=3 if i else np.ones(len(y),bool)
            y=y[keep]
            record['written'+s]=choice[keep]
            record['sha'+s]=sha(y)
            p=np.vstack([readout(y[t:t+48],c)[0] for t in range(0,len(y),48)])
            record['label'+s]=p[:,0]
            record['probe'+s]=p[:,1:]
            assert np.array_equal(choice[keep],p[:,1]),'beta readback failed'
            np.save(loc/f'{k}_{s}.npy',y)
            stamp(k,s,y.shape,record['sha'+s])
            del y,x
    np.savez_compressed(loc/f'{k}.npz',**record)
if __name__=='__main__':
    for r in seeds:make(sys.argv[1],r)

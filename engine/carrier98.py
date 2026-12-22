from native import *
import normal66 as B, gc
def native(C,names):
    ep.CHANNELS=tuple(names)
    for fn in ['spec','back']:
        base=getattr(ep,fn)
        setattr(ep,fn,change(base,{'22':str(C)}))
    for fn in ['centered','parameters','make','tail']:
        f=getattr(B,fn)
        setattr(B,fn,change(f,{'22':str(C)}))
    B.refresh(790001)
def generate(d):
    p=out98(d);c=ch(d)
    if (p/'base.ok').exists():return
    a,b=src98(d);names=list(ep.CHANNELS) if c==22 else [r.split()[1]for r in (dataset/'ZJU_MI4'/'electrodes.ced').read_text().splitlines()[1:] if r.strip()]
    native(c,names)
    target=B.parameters(a.w);tr=B.make(a,target,True);te=B.make(b,target,False)
    opts=ep._Settings();init={}
    for i,k in enumerate(ep.ORDER):
        ix=ep.masks(250)[k];f=p/('start_'+k+'.npz')
        if not f.exists():
            z,t,log1,log2,*others=ep.fit_energy_shape_phase(tr,te,k,opts,opts.seed+100000*(i+1))
            p1,p2=others[:2]
            r=ep.fit_spatial_component(tr,te,k,z,t,p1,p2,opts,opts.seed+100000*(i+1)+1000)
            z1,z2=[(np.sqrt(.5*np.exp(np.clip(x,-40.,40.)))[...,None]*q).astype('c8')for x,q in [(log1,r[2]),(log2,r[3])]]
            assert z1.shape==(len(a.y),3,c,int(ix.sum())) and np.isfinite(z1).all()and np.isfinite(z2).all()
            np.savez(f,a=z1,b=z2)
            del z,t,p1,p2,r,z1,z2,others
        with np.load(f)as q:init[k]=(q['a'],q['b'])
        print(d,k,time.ctime(),flush=True)
    for seed in SEEDS:
        w,info=B.carrier(tr,te,init,seed,790001)
        for j,v in enumerate(w):
            assert v.shape[1:]==(c,750)and np.isfinite(v).all()
            np.save(p/f'base{seed}_{j}.npy',v)
        print('carrier',d,seed,time.ctime(),flush=True)
        del w
    (p/'base.ok').touch()
if __name__=='__main__':generate(sys.argv[1])

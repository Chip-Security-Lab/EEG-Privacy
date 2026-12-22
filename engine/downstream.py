"""Original downstream networks, retrained on this run only."""
import os
for v in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[v]='1'
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
os.environ['MKL_THREADING_LAYER']='SEQUENTIAL'
import torch
from core import *
import argparse, os, re, gc
os.environ["CUBLAS_WORKSPACE_CONFIG"]=":4096:8"

def cnn(channels,kind):
    # Same channel substitution as V99/common.py and V98/gpu98.py.
    src=Path(__file__).with_name('cnn_fixed.py')
    g={}
    txt=re.sub(r'(?<!\d)22(?!\d)',str(channels),src.read_text(encoding='utf-8-sig'))
    exec(compile(txt,src.name,'exec'),g)
    g['whole']=g['TemporalNet'] if kind==2 else g['WholeEEG']
    return g

def raw_task(g,x,y,z,sd):
    torch=g['torch']
    dev=g['net'].device
    a=torch.tensor(x,device=dev).unsqueeze(1)
    sig,mu=torch.std_mean(a,dim=(0,3),correction=0,keepdim=True)
    sig=sig.clamp_min(1e-6)
    m=g['fit72']((a-mu)/sig,y,4,'std',sd)
    del a
    return np.hstack([g['infer'](m,(torch.tensor(z[i:i+256],device=dev).unsqueeze(1)-mu)/sig)
                      for i in range(0,len(z),256)])

def run(d,r,job,seeds):
    src=lab(d,0);t=lab(d,1)

    is_raw=job.startswith('raw')
    key=job+'_'+d+('_0' if is_raw else '_'+str(r))
    path=work/'predictions'/(key+'.npz')
    path.parent.mkdir(exist_ok=True)
    if path.exists():return
    ykey='s' if job.startswith('id') else 'y'
    mode=0 if ykey=='y' else (2 if 'temp' in job else 1)
    z=raw(d,1) if is_raw else released(d,r,1)
    sub=t['run']>=3
    if job.endswith('same'):
        b=t['run'] if is_raw else t['run'][sub]
        x,z=z[(b>=3)&(b<=4)],z[b>=5]
        y=t[ykey][(t['run']>=3)&(t['run']<=4)]
        truth=t[ykey][t['run']>=5]
    else:
        x=raw(d,0) if is_raw else released(d,r,0)
        y=src[ykey];truth=t[ykey][sub]
    g=cnn(x.shape[1],mode)
    preds=[]
    for sd in (seeds if not mode else [3801]):
        if job=='raw':p=raw_task(g,x,y,z,sd)[sub]
        else:p=g['train72'](x,y,z,9 if mode else 4,'std',sd)
        assert len(p)==len(truth)
        preds.append(p)
        stamp(d,job,r,sd,len(p),np.mean(p==truth))
        gc.collect()
        g['torch'].cuda.empty_cache()
    np.savez_compressed(path,pred=np.stack(preds),truth=truth)

def lab(d,i):return vars(meta(d,i))
def released(d,r,i):return np.load(work/'waveforms'/f'{d}_{r}_{i}.npy',mmap_mode='r')
if __name__=='__main__':
    for d in sys.argv[2:]:
        if sys.argv[1]=='raw':
            for job in ['raw','raw-same']:run(d,0,job,[3801,3802,3803])
        else:
            for seed in seeds:
                for job in ['task','task-same','id-power','id-temp','id-power-same','id-temp-same']:
                    run(d,seed,job,[3801,3802,3803])

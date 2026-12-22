"""Retrain the original identity attackers on the newly generated waveforms."""
import torch
from core import *
import pandas as pd
import legacy,probes,byband,extra,audit
out=work/'attacks'
out.mkdir(exist_ok=True)
def load_pred(job):
    return np.load(work/'predictions'/f'{job}_{key}.npz')['pred']
def save_table(p,rows):
    t=p.with_suffix('.tmp')
    pd.DataFrame(rows).to_csv(t,index=False,encoding='utf-8-sig')
    t.replace(p)

def evaluate(d,r):
    global key
    key=f'{d}_{r}'
    pred=load_pred('task')
    rec={'task'+str(sd):v for sd,v in enumerate(pred,3801)}
    for md,suffix in [('cross',''),('later','-same')]:
        for j,name in enumerate(['power','temp'],1):
            rec[md+str(j)]=load_pred('id-'+name+suffix)[0]
    np.savez_compressed(out/f'joint_{key}.npz',**rec)
    legacy.table=lambda n,rows:save_table(out/(n+'.csv'),rows)
    for name,fn in [('legacy',legacy.legacy),('prob',probes.diagnose),('band',byband.check),('extra',extra.evaluate)]:
        flag=out/f'{name}_{key}.done'
        if not flag.exists():
            stamp(key,name)
            fn(d,r,*(['attacks'] if name in ('band','extra') else []))
            gc.collect()
            flag.touch()
    claims={}
    audit.identity(d,r,vars(meta(d,0)),vars(meta(d,1)),pred,claims)
    audit.factors(d,r,np.load(work/'waveforms'/f'{key}_1.npy',mmap_mode='r'),pred,claims)
    rows=[]
    for (dr,mode,source,r0,sd,name),(hits,n) in claims.items():
        cap=(3*n-1)//20
        rows.append(dict(方案='C',数据组='BCI IV 2a' if d.startswith('BCI') else 'ZJU-MI4',方向=dr,登记=mode,来源=source,保护种子=r0,CNN种子=sd,识别器=name,命中=hits,查询=n,超限=int(hits>cap),准确率=hits/n,最多允许=cap,超出命中数=max(hits-cap,0)))
    assert len(rows)==(356 if r==seeds[0] else 352),len(rows)
    save_table(out/f'identity_{key}.csv',rows)
    stamp(key,'done',len(rows))

if __name__=='__main__':
    for r in ([int(sys.argv[2])] if len(sys.argv)>2 else seeds):
        evaluate(sys.argv[1],r)

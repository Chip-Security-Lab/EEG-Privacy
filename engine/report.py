"""Accuracy counts for Scheme C. No historical predictions or reference values are read."""
from core import *
import pandas as pd

def name(d):
    return 'BCI IV 2a' if d.startswith('BCI') else 'ZJU-MI4'

def tasks(d):
    rows=[]
    def read(job,r):
        with np.load(work/'predictions'/f'{job}_{d}_{r}.npz') as a:
            return a['pred'],a['truth']
    t=meta(d,1)
    tail=t.run[t.run>=3]>=5
    for r in seeds:
        for tag in ('跨录制3至6','跨录制5至6','同录制5至6'):
            post='-same' if tag.startswith('同') else ''
            rawp,y=read('raw'+post,0)
            newp,b=read('task'+post,r)
            assert np.array_equal(y,b) and np.array_equal(y,t.y[t.run>=(5 if post else 3)])
            assert rawp.shape==newp.shape==(3,len(y))
            mask=tail if tag=='跨录制5至6' else slice(None)
            for sd,(a,z) in enumerate(zip(rawp,newp),3801):
                x=(a==y)[mask]
                q=(z==y)[mask]
                rows.append(dict(方案='C',数据组=name(d),方向=d,种子=r,任务口径=tag,CNN种子=sd,查询=len(x),原始命中=int(x.sum()),波形命中=int(q.sum()),由错到对=int((~x&q).sum()),由对到错=int((x&~q).sum())))
    return rows

def export(df,n):
    dest=work/(n+'.csv')
    df.to_csv(dest.with_suffix('.tmp'),index=False,encoding='utf-8-sig')
    dest.with_suffix('.tmp').replace(dest)

def summarize(ds):
    task=pd.DataFrame([row for d in ds for row in tasks(d)])
    export(task,'CNN_Task_Results')
    ids=pd.concat([pd.read_csv(work/'attacks'/f'identity_{d}_{r}.csv') for d in ds for r in seeds],ignore_index=True)
    assert len(ids)==708*len(ds)
    assert not ids.duplicated(['方向','登记','来源','保护种子','CNN种子','识别器']).any()
    assert (ids.超限==(ids.命中*20>=ids.查询*3)).all()
    export(ids,'Identity_Results')
    out=[];text=[]
    for dataset in task.数据组.unique():
        f=task[task.数据组==dataset]
        h=ids[ids.数据组==dataset]
        def rate(tag,key='波形命中'):
            m=f[f.任务口径==tag]
            return m[key].sum()/m.查询.sum()
        base=rate('跨录制3至6','原始命中')
        protected=rate('跨录制3至6')
        row=dict(数据组=dataset,方案='C',原始任务=base,波形任务=protected,任务变化百分点=100*(protected-base),跨录制5至6=rate('跨录制5至6'),同录制5至6=rate('同录制5至6'),超限项=int(h.超限.sum()),隐私达标='否' if h.超限.any() else '是')
        text.append(f"{dataset}   raw {base:.4%}   protected {protected:.4%}   change {100*(protected-base):+.4f} pp")
        for mode in ['同录制','跨录制']:
            a=h[h.登记==mode]
            k=a.loc[(a.命中/a.查询).idxmax()]
            row[mode]=k.命中/k.查询
            row[mode+'命中']=f'{k.命中}/{k.查询}'
            row[mode+'最高项']=f'{k.方向} | {k.保护种子} | {k.CNN种子} | {k.识别器}'
            text.append(f"  {mode}   max ID {row[mode]:.4%}   {row[mode+'命中']}   {row[mode+'最高项']}")
        out.append(row)
    export(pd.DataFrame(out),'Scheme_C_Summary')
    (work/'summary.txt').write_text('\n'.join(text)+'\n',encoding='utf-8-sig')
    print(*text,sep='\n')
if __name__=='__main__':
    summarize(sys.argv[1:] or dirs)

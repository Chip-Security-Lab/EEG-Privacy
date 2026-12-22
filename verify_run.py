"""Verify a completed run from its own files, with no access to a historical project."""
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import hashlib

def verify(directory):
    config=json.loads((directory/'manifest.json').read_text('utf-8'))
    ds=[group+side for group in config['groups'] for side in 'TE']
    task=pd.read_csv(directory/'CNN_Task_Results.csv')
    ids=pd.read_csv(directory/'Identity_Results.csv')
    summary=pd.read_csv(directory/'Scheme_C_Summary.csv')
    assert len(task)==18*len(ds) and len(ids)==708*len(ds)
    assert (ids.超限==(ids.命中*20>=ids.查询*3)).all()
    assert ((ids.命中>=0)&(ids.命中<=ids.查询)).all()
    assert (task.原始命中+task.由错到对-task.由对到错==task.波形命中).all()
    obs=[]
    earlier=directory/'stage_run_hashes.json'
    old=json.loads(earlier.read_text('utf8')) if earlier.exists() else None
    for d in ds:
        n=22 if d.startswith('BCI') else 62
        lab=[]
        for i in (0,1):
            with np.load(directory/'inputs'/(d[:3]+str(int(d[-1]=='E')^i)+'.npz')) as a:
                lab.append(dict(a))
        b=lab[1]
        for r in config['seeds']:
            tag=f'{d}_{r}'
            with np.load(directory/'waveforms'/f'{tag}.npz') as rec:
                for i in (0,1):
                    stem=tag+'_'+str(i)
                    w=np.load(directory/'waveforms'/(stem+'.npy'),mmap_mode='r')
                    size=len(lab[0]['y']) if i==0 else int((b['run']>=3).sum())
                    assert w.shape==(size,n,750) and w.dtype==np.float32
                    assert w.flags.c_contiguous
                    value=hashlib.sha256(w).hexdigest()
                    assert value==str(rec['sha'+str(i)]),stem
                    if old is not None:assert value==old[stem],stem
                    obs.append(dict(waveform=stem,trials=size,channels=n,samples=750,sha256=value))
                    del w
            for same in (False,True):
                suf='-same' if same else ''
                ix=b['run']>=(5 if same else 3)
                for job in ['raw','task','id-temp','id-power']:
                    fn=f'{job}{suf}_{d}_{0 if job=="raw" else r}.npz'
                    with np.load(directory/'predictions'/fn)as a:
                        truth=b['s' if job.startswith('id') else 'y'][ix]
                        assert np.array_equal(a['truth'],truth),fn
                        if job.startswith('id'):
                            q=ids[(ids.方向==d)&(ids.保护种子==r)&(ids.登记==('同录制' if same else '跨录制'))&(ids.识别器==job[3:])]
                            assert len(q)==1 and q.命中.item()==(a['pred'][0]==truth).sum()
                        else:
                            q=task[(task.方向==d)&(task.种子==r)&(task.任务口径==('同录制5至6' if same else '跨录制3至6'))].sort_values('CNN种子')
                            assert np.array_equal(q['原始命中' if job=='raw' else '波形命中'],(a['pred']==truth).sum(1))
    for item in summary.itertuples():
        t=task[(task.数据组==item.数据组)&(task.任务口径=='跨录制3至6')]
        assert np.isclose(item.波形任务,t.波形命中.sum()/t.查询.sum())
        assert np.isclose(item.原始任务,t.原始命中.sum()/t.查询.sum())
        for mode in ('同录制','跨录制'):
            q=ids[(ids.数据组==item.数据组)&(ids.登记==mode)]
            assert np.isclose(getattr(item,mode),(q.命中/q.查询).max())
    pd.DataFrame(obs).to_csv(directory/'waveform_hashes.csv',index=False,encoding='utf-8-sig')
    print(f'OK: {len(obs)} waveforms, {len(task)} task rows, {len(ids)} identity rows.')
if __name__=='__main__':
    verify(Path(sys.argv[1]))

"""Optional post-run audit. No frozen arrays enter the experiment."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd

def compare(run,archive):
    out=run/'comparison'
    out.mkdir(exist_ok=True)
    def write(df,n):
        df.to_csv(out/(n+'.csv'),index=False,encoding='utf-8-sig')
    def merge(file,keys,columns):
        new=pd.read_csv(run/file)
        old=pd.read_csv(archive/'04_Results'/file)
        old=old.loc[old.数据组.isin(new.数据组.unique())]
        allrows=old[keys+columns].merge(new[keys+columns],on=keys,how='outer',
                                      validate='one_to_one',suffixes=('_archive','_new'),indicator=True)
        if not allrows['_merge'].eq('both').all():
            raise ValueError(f'Different experiment keys in {file}')
        return allrows.drop(columns='_merge')
    summary=merge('Scheme_C_Summary.csv',['数据组','方案'],['原始任务','波形任务','同录制','跨录制','超限项'])
    for k in ['原始任务','波形任务','同录制','跨录制']:
        summary[k+'_变化百分点']=100*(summary[k+'_new']-summary[k+'_archive'])
    write(summary,'summary_diff')
    task=merge('CNN_Task_Results.csv',['方案','数据组','方向','种子','任务口径','CNN种子'],['查询','原始命中','波形命中','由错到对','由对到错'])
    identity=merge('Identity_Results.csv',['方案','数据组','方向','登记','来源','保护种子','CNN种子','识别器'],['查询','命中'])
    for name,frame,col in [('task',task,'波形命中'),('identity',identity,'命中')]:
        assert frame.查询_archive.eq(frame.查询_new).all()
        frame['命中差']=frame[col+'_new']-frame[col+'_archive']
        frame['变化百分点']=frame.命中差*100/frame.查询_new
        write(frame,name+'_diff')
        print(name,'identical hit counts:',int(frame.命中差.eq(0).sum()),'/',len(frame))
    print('raw:',int(task.原始命中_archive.eq(task.原始命中_new).sum()),'/',len(task))
    cfg=archive/'03_Experiment_Settings'
    ref=archive/'05_Frozen_Models_and_Inputs'
    orig=archive/'04_Results'/'Archived_Predictions'
    meta=pd.read_csv(cfg/'Native_Channels_and_Raw_Input_Hashes.csv')
    trace=[]
    for d in task.方向.unique():
        with np.load(run/'front'/f'original_{d}.npz') as f,np.load(run/'front'/f'{d}_model.npz') as new,np.load(ref/'Frontend_Models'/'V119'/f'{d}_model.npz') as old:
            for r in [104729,130363]:
                tag=f'{d}_{r}'
                with np.load(run/'waveforms'/f'{tag}.npz') as now,np.load(ref/'Waveform_Checks'/f'C_{tag}.npz') as before:
                    for i,part in enumerate(['训练','留出']):
                        sha=str(f[['src','te'][i]])
                        t=meta[(meta.方向==d)&(meta.用途==part)].iloc[0]
                        a='h'+str(i)
                        w='written'+str(i)
                        key='sha'+str(i)
                        trace.append(dict(方向=d,种子=r,用途=part,原始试次哈希一致=(sha==t.波形摘要),原始试次=t.试次,
                            前置得分最大绝对误差=float(np.max(abs(new[a]-old[a]))),动作写入不同数=int((now[w]!=before[w]).sum()),
                            写入总数=len(now[w]),最终波形哈希一致=bool(now[key]==before[key]),原波形哈希=str(before[key]),新波形哈希=str(now[key])))
    write(pd.DataFrame(trace),'stage_checks')
    print(summary.to_string(index=False))
    print(out)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('run',type=Path)
    p.add_argument('archive',type=Path)
    args=p.parse_args()
    compare(args.run.resolve(),args.archive.resolve())

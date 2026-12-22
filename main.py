"""Scheme C. Run this file directly to train and evaluate both datasets."""
import argparse
import datetime as dt
import hashlib
import importlib.metadata as metadata
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys

ROOT=Path(__file__).resolve().parent
DATA=ROOT/'data'
ENGINE=ROOT/'engine'
RUNS=ROOT/'runs'
ENV={
    'PYTHONUTF8':'1','PYTHONIOENCODING':'utf-8','PYTHONDONTWRITEBYTECODE':'1',
    'CUBLAS_WORKSPACE_CONFIG':':4096:8','MKL_THREADING_LAYER':'SEQUENTIAL',
    'OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1'
}
PACKAGES=['numpy','scipy','scikit-learn','pandas','mne','threadpoolctl','torch']
SEEDS=(104729,130363)
def inputs(groups):
    paths=[]
    if 'BCI' in groups:
        for day in 'TE':
            for user in range(1,10):
                tag=f'A{user:02d}{day}'
                paths.extend([DATA/'BCI_IV_2a'/'GDF'/(tag+'.gdf'),
                              DATA/'BCI_IV_2a'/'Ground_Truth_Labels'/(tag+'.mat')])
    if 'ZJU' in groups:
        base=DATA/'ZJU_MI4'
        j=base/'inputs_ZJU.json'
        entries=json.loads(j.read_text('utf-8-sig'))
        paths.extend([j,base/'electrodes.ced'])
        names=[a['saved'] for a in entries if a['file'].endswith('_calibration.mat')]
        if len(set(names))!=18:raise ValueError('ZJU calibration manifest')
        paths.extend(base/n for n in names)
    return paths

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as fp:
        for chunk in iter(lambda:fp.read(4194304),b''):
            h.update(chunk)
    return h.hexdigest()

def preflight(groups):
    env={p:metadata.version(p) for p in PACKAGES}
    import torch
    gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'
    print('Python',sys.executable,platform.python_version(),gpu,env,flush=True)
    files=inputs(groups)
    for p in files:
        if not p.is_file():raise FileNotFoundError(p)
    digests={p.relative_to(ROOT).as_posix():sha(p) for p in files}
    expected=json.loads((ROOT/'raw_sha256.json').read_text('utf-8'))
    for k,v in digests.items():
        if expected.get(k)!=v:raise ValueError('Raw file checksum mismatch: '+k)
    code={p.relative_to(ROOT).as_posix():sha(p) for p in sorted(ENGINE.rglob('*.py'))+[ROOT/'main.py']}
    print('Raw files verified:',len(files),'Free disk: %.1f GiB'%(shutil.disk_usage(ROOT).free/2**30),flush=True)
    return dict(groups=groups,raw=digests,code=code,python=platform.python_version(),
                executable=sys.executable,versions=env,device=gpu,settings=ENV,seeds=list(SEEDS),
                cnn_seeds=[3801,3802,3803])

def free_scratch(directory,groups):
    # The original recordings, labels, model parameters, predictions and final EEG are retained.
    files=[]
    for g in groups:
        files.extend(directory/'inputs'/f'{g}{i}.npy' for i in (0,1))
        for side in 'TE':
            d=g+side
            files.append(directory/'inputs'/f'scaled_{d}.npy')
            base=directory/'intermediate'/d
            for band in ('alpha','beta','gamma','delta','theta'):
                files.append(base/f'start_{band}.npz')
            for r in SEEDS:
                for i in (0,1):
                    for prefix in ('base','o','v'):
                        files.append(base/f'{prefix}{r}_{i}.npy')
    for file in files:
        if file.is_file() and file.resolve().is_relative_to(directory.resolve()) and not file.is_symlink():
            file.unlink()

def execute(directory,groups,keep=False):
    log=directory/'run.log'
    dirs=[g+t for g in groups for t in 'TE']
    def say(msg):
        print(msg,flush=True)
        with log.open('a',encoding='utf8')as f:f.write(msg+'\n')
    def stage(module,*args):
        cmd=[sys.executable,'-B','-u',str(ENGINE/(module+'.py')),*map(str,args)]
        label=' '.join([module,*map(str,args)])
        say(f'[{dt.datetime.now():%H:%M:%S}] {label}')
        env=dict(os.environ,SC_RUN=directory.name,SC_DATA=str(DATA))
        with subprocess.Popen(cmd,cwd=ROOT,env=env,stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT,text=True,encoding='utf8',errors='replace') as proc:
            for line in proc.stdout:say(line.rstrip())
            if proc.wait():raise RuntimeError('Stage failed: '+label)
    for g in groups:
        stage('core',g)
        for d in [g+'T',g+'E']:
            stage('front114',d)
            stage('cpu114',d)
            stage('fusion',d)
            stage('carrier98',d)
            for seed in SEEDS:stage('work98',d,seed)
            stage('late98',d)
            stage('release',d)
            stage('downstream','raw',d)
            stage('downstream','protected',d)
            for seed in SEEDS:stage('attacks',d,seed)
    stage('report',*dirs)
    say('Results: '+str(directory/'Scheme_C_Summary.csv'))
    (directory/'COMPLETE').write_text(dt.datetime.now().isoformat(),encoding='utf8')
    if not keep:
        free_scratch(directory,groups)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset',choices=['both','BCI','ZJU'],default='both')
    parser.add_argument('--keep-intermediate',action='store_true',help='Also retain scratch arrays after success.')
    parser.add_argument('--check',action='store_true',help='Verify installation and raw files only.')
    parser.add_argument('--resume',metavar='RUN',help='Resume a run created here after interruption.')
    args=parser.parse_args()
    os.environ.update(ENV)
    groups=['BCI','ZJU'] if args.dataset=='both' else [args.dataset]
    if args.resume:
        root=(RUNS/args.resume).resolve()
        if root.parent!=RUNS.resolve():raise ValueError('Invalid run name')
        record=json.loads((root/'manifest.json').read_text('utf8'))
        groups=record['groups']
    manifest=preflight(groups)
    if args.check:return
    if args.resume:
        if record!=manifest:raise ValueError('Code, environment or data changed. Start a new run.')
        if (root/'COMPLETE').exists():
            print((root/'summary.txt').read_text('utf-8-sig'))
            print(root)
            return
    else:
        root=RUNS/dt.datetime.now().strftime('%Y%m%d_%H%M%S_%f')
        root.mkdir(parents=True,exist_ok=False)
        (root/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf8')
    print('Output:',root,flush=True)
    try:execute(root,groups,args.keep_intermediate)
    except (Exception,KeyboardInterrupt):
        print(f'Log: {root/"run.log"}\nResume: python main.py --resume {root.name}',flush=True)
        raise

if __name__=='__main__':main()

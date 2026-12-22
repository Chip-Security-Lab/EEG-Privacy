"""Trial metadata and raw-data preparation. Everything under runs is generated locally."""
from pathlib import Path
import os,sys,time,ast,gc,csv,hashlib,json
from types import SimpleNamespace as NS
import numpy as np
from scipy import fft,signal,linalg
from scipy.io import loadmat
home=Path(__file__).resolve().parents[1]
dataset=Path(os.environ.get('SC_DATA',home/'data'))
work=home/'runs'/os.environ['SC_RUN']
facts=work/'front'
tmp=work/'inputs'
for path in (facts,tmp):path.mkdir(exist_ok=True,parents=True)
dirs=['BCIT','BCIE','ZJUT','ZJUE']
seeds=[104729,130363]
def stamp(*a):print(time.strftime('%H:%M:%S'),*a,flush=True)
def sha(w):return hashlib.sha256(np.ascontiguousarray(w)).hexdigest()
def ix(d,i):return d[:3]+str(int(d[-1]=='E')^i)
def raw(d,i):return np.load(tmp/(ix(d,i)+'.npy'),mmap_mode='r')
def meta(d,i):return NS(**dict(np.load(tmp/(ix(d,i)+'.npz'))))
def library(name):return (Path(__file__).parent/'parts'/(name+'.py')).read_text(encoding='utf-8-sig')
def bring(env,name,fns,edits=None):
 src=library(name)
 for u in ast.parse(src).body:
  if getattr(u,'name','')not in fns:continue
  text='\n'.join(src.splitlines()[min([a.lineno for a in u.decorator_list]+[u.lineno])-1:u.end_lineno])
  if edits:
   for a,b in edits.items():text=text.replace(a,b)
  exec(compile(text,name+'.py','exec'),env)
ep=NS(norms=lambda x:np.linalg.norm(x.reshape(len(x),-1),axis=1))
BANDS=((1,4),(4,8),(8,13),(13,30),(30,46))
bring(globals(),'normal66',['bandnorms'])
bring(globals(),'pre98',['ref98','center98','pre98','batch98'])
def inputs(d):return raw(d,0),np.load(tmp/('scaled_'+d+'.npy'),mmap_mode='r'),meta(d,0)
def spec(w):return fft.rfft(w.reshape(len(w),-1,3,250),axis=-1,norm='ortho')
def inv(z):return np.ascontiguousarray(fft.irfft(z,n=250,axis=-1,norm='ortho').reshape(len(z),-1,750),dtype='f4')
jj=NS(spec=spec,inv=inv)
def zju(day):
 base=dataset/'ZJU_MI4'
 files=json.loads((base/'inputs_ZJU.json').read_text('utf-8-sig'))
 items=sorted([f for f in files if f"/s{day+1}_calibration.mat" in f['file']],key=lambda v:v['file'])
 assert len(items)==9
 x=[];labels=[]
 for j,item in enumerate(items):
  p=base/item['saved']
  assert hashlib.sha256(p.read_bytes()).hexdigest()==item['sha256']
  a=loadmat(p)
  w=a['EEG_data'].transpose(2,0,1)[:,:,384:1152]
  x.append(signal.resample_poly(w.astype('f8'),250,256,axis=2,padtype='line').astype('f4'))
  labels.append(np.array([0,1,3,2])[a['labels'].ravel().astype(int)-1])
 return np.concatenate(x),np.repeat(np.arange(9),240),np.concatenate(labels),np.arange(2160)%240//40+1
def prepare(group):
 offset=0
 for i in (0,1):
  if group=='ZJU':x,s,y,b=zju(i)
  else:
   from bci import read_gdf
   x,s,y,b=read_gdf(dataset/'BCI_IV_2a',i)
  assert np.isfinite(x).all() and len(s)==len(y)==len(x)==len(b)
  u=np.arange(offset,offset+len(x));offset+=len(x)
  np.save(tmp/f'{group}{i}.npy',x)
  np.savez(tmp/f'{group}{i}.npz',**{k:np.asarray(v,'i4') for k,v in dict(s=s,y=y,run=b,gr=b,uid=u).items()})
  stamp('RAW',group,i,x.shape,sha(x))
  del x
 for d in [group+'T',group+'E']:
  ref=ref98(raw(d,0))
  np.save(tmp/('scaled_'+d+'.npy'),batch98(lambda w:pre98(w,ref),raw(d,1)))
  np.savez(facts/f'original_{d}.npz',ref=ref,src=sha(raw(d,0)),te=sha(raw(d,1)))
if __name__=='__main__':prepare(sys.argv[1])

ref=facts
tags=['F','G','O']
def ready(p):
 if not p.exists():raise FileNotFoundError(p)
def original(d,i):return np.load(facts/f'{d}_orig.npz')[['fit','test'][i]]
def views(d,i):return np.split(np.load(facts/f'{d}_pre.npz')['views'],[len(meta(d,0).y)])[i]
def load_layers(d,i):
 with np.load(facts/f'{d}_layers.npz')as m:return {k[:-1]:m[k]for k in m.files if k.endswith(str(i))}

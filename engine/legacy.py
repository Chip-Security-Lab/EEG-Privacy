from common import *
import re, gc
from types import ModuleType
work=runroot/'waveforms'
def module(name,c):
 src=(home/'evaluation'/f'{name}.py').read_text(encoding='utf-8-sig')
 txt=re.sub(r'(?<![.\w])22(?!\w)',str(c),src)
 ctx=ModuleType(name)
 exec(txt,vars(ctx))
 return ctx
def split(ys,rs):
 yield 'cross',0,np.arange(len(ys[0])),np.arange(len(ys[1]))
 yield 'later',1,np.flatnonzero(rs[1]<=3),np.flatnonzero(rs[1]>3)
def tab(y,p):return np.bincount(9*y+p,minlength=81).reshape(9,9)
def inputs(d,r):return [np.load(work/f'{d}_{r}_{i}.npy',mmap_mode='r')for i in range(2)],[db(d,r,i)[1]for i in range(2)]
def legacy(d,r):
 X,L=inputs(d,r);c=X[0].shape[1]
 ids=[l.s for l in L];runs=[l.run for l in L];rec={}
 t=time.time()
 def save(tag,j,z):rec[tag]=z
 lin,energy,classic,sign,ro=[module(k,c)for k in ('linear_tests','identity_energy','identity_features','identity_sign','waveform_readout')]
 for u in (lin,energy,classic,sign):
  u.fetch=lambda j:(X,ids,runs);u.split=split;u.tab=tab;u.save=save;u.key=str;u.get_labels=lambda s,j:L[j]
 lin.extract=ro.extract;lin.WaveformLDA=ro.WaveformLDA
 job='native',d,r
 rec['linear']=lin.go(job)
 def extract(fun,w):
  res={}
  for k in range(0,len(w),72):
   h=fun(w[k:k+72])
   for key,v in h.items():
    if key not in res:res[key]=np.empty((len(w),v.shape[1]),dtype=v.dtype)
    res[key][k:k+len(v)]=v
  return res
 ft=energy.ft;energy.ft=lambda w:(extract(lambda b:ft(b)[0],w),None,None)
 energy.calc(job)
 F=[extract(classic.features,w)for w in X]
 sign.FF=F;sign.ids98=ids;sign.runs98=runs
 rec['sign']=sign.one((d,r,'native'))
 classic.features=lambda w: F[int(w is X[1])]
 classic.calc(job)
 del F,sign.FF;gc.collect()
 def getb(w):
  z=fft.rfft(w.astype('f8').reshape(len(w),c,3,250),norm='ortho')[...,13:30].reshape(len(w),c,51)
  I,J=np.triu_indices(c,1)
  def rho(x):
   a=(x@x.conj().swapaxes(1,2))[:,I,J]
   return np.column_stack([a.real,a.imag])
  return dict(b=np.column_stack([rho(unit(z,2)),rho(z/np.maximum(abs(z),1e-12)/np.sqrt(51))]))
 B=[extract(getb,w)['b']for w in X];out=[]
 for mode,i,tr,te in split(ids,runs):
  m={}
  for name in ['focus','classic']:
   for k,mat in rec[name][mode].items():m[k]=int(np.trace(mat))
  for k,v in rec['linear'][mode].items():m['extra_'+k]=v
  for z in rec['sign']:
   if z['metric']==mode:m['check_'+z['key']]=z['adaptive']
  for nm,sl in [('rho',slice(None,c*(c-1))),('phi',slice(c*(c-1),None)),('joint',slice(None))]:
   for key,p in classic.trainfit(B[i][tr,sl],B[1][te,sl],ids[i][tr],nm).items():m['β_'+key]=int((p.argmax(1)==ids[1][te]).sum())
  assert len(m)==69
  out.extend([dict(mode=mode,name=k,hits=h,n=len(te))for k,h in m.items()])
 table(f'legacy_{d}_{r}',out)
 print('identity',d,r,round(time.time()-t,1),flush=True)

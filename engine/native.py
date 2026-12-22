from core import *
import inspect,subprocess
import eeg_protection as ep
SEEDS=seeds
def ch(d):return 22 if d.startswith('BCI')else 62
def out98(d):
 p=work/'intermediate'/d
 p.mkdir(parents=True,exist_ok=True)
 return p
def labs(d):return [meta(d,i)for i in (0,1)]
def src98(d):return [NS(**vars(m),w=raw(d,i))for i,m in enumerate(labs(d))]
def dump(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2,default=float),encoding='utf-8')
def digest(x):return sha(x)
def change(fn,rep,**kw):
 s=inspect.getsource(fn)
 for old,new in rep.items():
  assert old in s,old
  s=s.replace(old,new)
 ctx={**vars(inspect.getmodule(fn)),**kw}
 exec(compile(s,'native_'+fn.__name__,'exec'),ctx)
 return ctx[fn.__name__]

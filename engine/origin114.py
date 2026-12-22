from core import *
from scipy.special import softmax
def one(d):
 p=facts/f'{d}_orig.npz'
 if p.exists():return
 ready(facts/f'{d}_pre.npz')
 a=inputs(d)[2];C=raw(d,0).shape[1];I,J=np.triu_indices(C,1)
 g=dict(np=np,linalg=linalg,fft=fft,spec=jj.spec,NC=C,I=I,J=J,softmax=softmax)
 for mod,fns in [('early98',['orth']),('latepart98',['five','fit','des','apply'])]:
  src=(Path(__file__).parent/'parts'/(mod+'.py')).read_text(encoding='utf-8-sig')
  for u in ast.parse(src).body:
   if getattr(u,'name','')in fns:exec(ast.get_source_segment(src,u),g)
 f,F=np.split(np.load(facts/f'{d}_pre.npz')['z'],[len(a.s)])
 x=batch98(g['five'],raw(d,0));q=np.zeros_like(f)
 for h in range(1,7):
  m=a.run!=h
  c=g['fit'](x[m],f[m],a.s[m],a.y[m],a.run[m]);q[~m]=g['apply'](x[~m],f[~m],c)
 c=g['fit'](x,f,a.s,a.y,a.run);Q=g['apply'](batch98(g['five'],raw(d,1)),F,c)
 assert np.isfinite(Q).all()and np.isfinite(q).all()
 np.savez_compressed(p.with_suffix('.part.npz'),fit=q,test=Q,**c);p.with_suffix('.part.npz').replace(p)

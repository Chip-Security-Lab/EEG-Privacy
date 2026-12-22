from core import *
from scipy.special import softmax,logsumexp
from scipy.optimize import minimize
def combine(d):
 p=facts/f'{d}_pre.npz'
 if p.exists():return
 assert all((facts/f'{d}_{k}.npz').is_file()for k in ['expert','raw','band','contrast','local'])
 a=inputs(d)[2]
 def join(k,axis=0):
  with np.load(facts/f'{d}_{k}.npz')as t:return np.concatenate([t['fit'],t['test']],axis)
 with np.load(facts/f'{d}_expert.npz')as t:fx=np.vstack((t['basis0'],t['basis1']))
 prim=np.stack([join(k)for k in ['raw','band','contrast']])
 L=join('local')
 g=dict(np=np,linalg=linalg,minimize=minimize,softmax=softmax,logsumexp=logsumexp)
 for name,fs in [('base60',['norm']),('in61',['blocks','transform','fit_joint','score']),('fit62',['cell_operator','interactions','matched','phi','calibrate']),('kern62',['fit_weights','affinity']),('adapt62',['views_from','specfit','adaptive'])]:bring(g,name,fs)
 base=.75*g['norm'](prim).mean(0)+.25*g['norm'](L)
 X=np.concatenate([base[None],prim,L[None],join('expert',1)])
 assert X.shape==(17,len(fx),4)
 def parts(d):
  for k in range(7):
   ix=np.flatnonzero(a.run!=k)
   sel=np.flatnonzero(a.run==k)if k else np.arange(len(a.s),len(base))
   yield ix,sel,a.s[ix],a.y[ix],None,None,None
 aux=dict(q=np.zeros((len(base),9)),views=np.zeros((len(base),17,4)))
 g.update(parts=parts,getbasis=lambda *u:fx,getdata=lambda d:(a,None,base,None,None),Xs=lambda d:X,aux=aux)
 bring(g,'more62',['stdclip','compute'],{'old=score(X[:,ix],mix)':"old=score(X[:,ix],mix);aux['q'][t]=q;aux['views'][t]=f[t]"})
 outputs,par=g['compute'](d,[(.25,1.,1.65,.1)])
 z=next(iter(outputs.values()));par=next(iter(par.values()))
 assert np.isfinite(z).all()
 np.savez_compressed(p.with_suffix('.part.npz'),z=z,**aux,**par);p.with_suffix('.part.npz').replace(p)
 stamp(d,'source fit',np.mean(z[:len(a.y)].argmax(1)==a.y),'complete',z.shape)

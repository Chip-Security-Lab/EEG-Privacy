"""Recover all frozen post-fusion maps. Audit against original held and source out-of-fold scores."""
from core import *
from scipy.special import softmax,logsumexp
from scipy.optimize import minimize
def fold17(X,scale,weights):
 center=X-X.mean(2,keepdims=True)
 rms=np.sqrt(np.mean(center**2,axis=2))
 divisor=np.maximum(scale[:,None],rms/2)
 f=.25*divisor[1:5]/(np.sqrt(rms[1:5]**2+1e-6)*divisor[0])
 W=weights[:,1:].copy()
 W[:,:4]+=weights[:,:1]*f.T
 return W
def reproduce(d):
 a=meta(d,0);n=len(a.y)
 def join(k,axis=0):
  with np.load(ref/f'{d}_{k}.npz')as t:return np.concatenate([t['fit'],t['test']],axis)
 with np.load(ref/f'{d}_expert.npz')as t:fx=np.vstack((t['basis0'],t['basis1']))
 prim=np.stack([join(k)for k in ['raw','band','contrast']])
 local=join('local')
 g=dict(np=np,linalg=linalg,minimize=minimize,softmax=softmax,logsumexp=logsumexp)
 for name,fs in [('base60',['norm']),('in61',['blocks','transform','fit_joint','score']),('fit62',['cell_operator','interactions','matched','phi','calibrate']),('kern62',['fit_weights','affinity']),('adapt62',['views_from','specfit','adaptive'])]:bring(g,name,fs)
 mix0=.75*g['norm'](prim).mean(0)+.25*g['norm'](local)
 X=np.concatenate([mix0[None],prim,local[None],join('expert',1)])
 def parts(d):
  for k in range(7):
   ix=np.flatnonzero(a.run!=k);sel=np.flatnonzero(a.run==k)if k else np.arange(n,len(mix0))
   yield ix,sel,a.s[ix],a.y[ix],None,None,None
 aux=dict(w16=np.zeros((len(mix0),16)),offset=np.zeros_like(mix0),matrix=np.zeros((len(mix0),4,4)),base=np.zeros_like(mix0))
 g.update(fold17=fold17,parts=parts,getbasis=lambda *u:fx,getdata=lambda d:(a,None,mix0,None,None),Xs=lambda d:X,aux=aux)
 bring(g,'more62',['stdclip','compute'],{'outputs.setdefault(name':"""aux['w16'][t]=fold17(X[:,t],mix[1],q@W2);aux['offset'][t]=cap*q@c2;aux['matrix'][t]=(q@coef.reshape(9,-1)).reshape(-1,4,4);aux['base'][t]=np.einsum('nj,njk->nk',q@W2,f[t]);outputs.setdefault(name"""})
 outputs,par=g['compute'](d,[(.25,1.,1.65,.1)])
 f=np.load(ref/f'{d}_pre.npz')['z']
 assert np.allclose(f,next(iter(outputs.values())),atol=1e-7)
 h=g['stdclip'](aux['base']-aux['offset'])
 assert np.allclose(h-np.einsum('ni,nij->nj',softmax(h,axis=1),aux['matrix']),f)
 return aux,f
def tail(b,m):
 x=b-m['offset'];x=x-x.mean(-1,keepdims=True);x=x/np.sqrt(np.mean(x*x,axis=1,keepdims=True)+.45**2)
 z=x-np.einsum('ni,nij->nj',softmax(x,axis=1),m['matrix'])
 D=m['local']+np.einsum('ni,nij->nj',softmax(z/.65,axis=1)-.25,m['cross'])
 D-=D.mean(1,keepdims=True)
 return softmax(z/.48,axis=1)-D*np.minimum(1,.225/np.linalg.norm(D,axis=1,keepdims=True).clip(1e-12))
def rows(d):
 a=meta(d,0);n=len(a.y);C=22 if d.startswith('BCI')else 62
 I,J=np.triu_indices(C,1)
 g=dict(np=np,linalg=linalg,fft=fft,spec=jj.spec,NC=C,I=I,J=J,softmax=softmax)
 for mod,fns in [('early98',['orth']),('latepart98',['five','fit','des','apply'])]:
  src=(Path(__file__).parent/'parts'/(mod+'.py')).read_text(encoding='utf-8-sig')
  for u in ast.parse(src).body:
   if getattr(u,'name','')in fns:exec(ast.get_source_segment(src,u),g)
 aux,f=reproduce(d);stamp(d,'first tail replayed')
 with np.load(ref/f'original_{d}.npz')as m:amp=m['ref'].item();dig=[m['src'].item(),m['te'].item()]
 def rawx(i):
  w=raw(d,i)
  assert sha(np.ascontiguousarray(w))==dig[i]
  return batch98(g['five'],w if not i else batch98(lambda x:pre98(x,amp),w))
 tr=rawx(0);tt=rawx(1);stamp(d,'raw verified',tr.shape)
 aux.update(local=np.zeros_like(f),cross=np.zeros((len(f),4,4)))
 for k in range(1,8):
  train=a.run!=k
  sel=np.flatnonzero(~train)if k<7 else np.arange(n,len(f))
  if k==7:cfg=dict(np.load(ref/f'{d}_orig.npz'))
  else:cfg=g['fit'](tr[train],f[:n][train],a.s[train],a.y[train],a.run[train])
  x=tr[~train]if k<7 else tt
  p=x.shape[1];z=((x-cfg['mu'])/cfg['sd']).clip(-4,4)/np.sqrt(p)
  aux['local'][sel]=z@cfg['W'][:p]
  aux['cross'][sel]=(.55*z@cfg['W'][p:].reshape(p,16)).reshape(len(x),4,4)
 h=tail(aux['base'],aux);refh=np.vstack([original(d,i)for i in [0,1]])
 stamp(d,'max diff',abs(h-refh).max())
 assert abs(h-refh).max()<1e-6 and np.array_equal(h.argmax(1),refh.argmax(1))
 V={name+str(i):x for name,z in aux.items()for i,x in enumerate(np.split(z,[n]))}
 np.savez_compressed(facts/f'{d}_layers.npz',**V,digest=np.array(dig))

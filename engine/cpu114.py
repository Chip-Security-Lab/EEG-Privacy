from core import *
def one(d):
 p=facts/f'{d}_expert.npz'
 if p.exists():return
 x,z,a=inputs(d);C=x.shape[1]
 g=dict(np=np,signal=signal,fft=fft,linalg=linalg,bins=[(4,8),(8,13),(13,20),(20,30),(30,44),(4,38)])
 for nm,fs in [('time60',['temporal','fit']),('wit60',['features']),('kern62',['basis_feat']),('expert98',['covscore'])]:bring(g,nm,fs,{'22':str(C)})
 def compute(w):
  h={}
  for i in range(0,len(w),64):
   u=w[i:i+64];v=g['temporal'](u)
   v.update({'b'+str(j):f for j,f in enumerate(g['features'](u))})
   v['kernel']=g['basis_feat'](u)
   if not h:h={k:np.empty((len(w),f.shape[1]))for k,f in v.items()}
   for k,f in v.items():h[k][i:i+len(u)]=f
  return h
 h=compute(x);tr=[];par=dict(basis0=h.pop('kernel'))
 for k,u in h.items():
  fit=g['covscore'] if k.startswith('b') else g['fit']
  pred=np.zeros((len(x),4))
  for f in range(1,7):
   m=a.run!=f
   pred[~m]=fit(u[m],a.y[m],u[~m])[0]
  _,mu,sd,P=fit(u,a.y,u[:1])
  par[k+'_mu']=mu;par[k+'_W']=P/sd[:,None];tr.append(pred)
 del h,u
 stamp(d,'fit',len(tr))
 h=compute(z);par['basis1']=h.pop('kernel')
 tt=np.stack([(u-par[k+'_mu'])@par[k+'_W']for k,u in h.items()])
 np.savez_compressed(p.with_suffix('.part.npz'),fit=np.stack(tr),test=tt,**par);p.with_suffix('.part.npz').replace(p);stamp(d,'ok')
if __name__=='__main__':
 for d in dirs:
  if d.startswith(sys.argv[1]):one(d)

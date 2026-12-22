"""Retain the exact four multiview CNN branches of the archived frontend, not the downstream model."""
import os
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
from core import *
import torch
from torch import nn
import torch.nn.functional as fn
torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
torch.backends.cudnn.allow_tf32=True;torch.set_num_threads(1)
D='cuda'if torch.cuda.is_available()else'cpu'
def one(d):
 x,z,a=inputs(d);C=x.shape[1]
 net=NS(device=D,torch=torch,nn=nn,epochs=40,batch=128,seed=3801)
 bring(vars(net),'wave_cnn',['WholeEEG','fit'],{'22':str(C)})
 g=dict(np=np,torch=torch,nn=nn,fn=fn,net=net,D=D,signal=signal)
 bring(g,'front59',['view','train','predict','save_model'],{'22,750':str(C)+',750'})
 bring(g,'cnn60',['Local','local_view','fit_local','logits'],{'22':str(C)})
 for k,seed in zip(['raw','band','contrast','local'],[17263,21283,32323,7331]):
  p=facts/f'{d}_{k}.npz'
  if p.exists():continue
  local=k=='local';view=g['local_view'] if local else lambda u:g['view'](u,k)
  tx=batch98(view,x);te=batch98(view,z)
  pred=g['logits'] if local else g['predict']
  o=np.zeros((len(a.y),4));t0=time.time()
  for h in [1,2,3,4,5,6,0]:
   stamp(d,k,"training fold",h)
   m=a.run!=h
   model=g['fit_local'](tx[m],a.y[m])if local else g['train'](tx[m],a.y[m],seed)
   if h:o[~m]=pred(model,tx[~m])
   else:
    t=pred(model,te)
    if local:torch.save(model.state_dict(),facts/f'{d}_{k}.pt')
    else:g['save_model'](model,facts/f'{d}_{k}.pt')
   del model
  np.savez_compressed(p,fit=o,test=t)
  stamp(d,k,'source',round(np.mean(o.argmax(1)==a.y),4),round(time.time()-t0,1))
  del tx,te;gc.collect();torch.cuda.empty_cache()
 (tmp/f'{d}_conv.ok').touch()
if __name__=='__main__':
 for d in sys.argv[1:]:one(d)


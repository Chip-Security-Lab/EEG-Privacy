from core import *
import pandas as pd,extra
out=work/'attacks'
SS=[3801,3802,3803]
SEEDS=seeds
def check(ok,reason):
    if not ok:raise ValueError(reason)
def load(p):
    with np.load(p) as a:return dict(a)
def predict(s,v,h):
    T=np.bincount(4*s+v,minlength=36).reshape(9,4)+1
    return (T/T.sum(1,keepdims=True)).argmax(0)[h]

def counts(s,j,k):
    return np.bincount(k*s+j,minlength=9*k).reshape(9,k)

def identity(d,r,a,b,pred,claims):
    k=f'{d}_{r}'
    m=dec=load(work/'waveforms'/(k+'.npz'))
    L=pd.read_csv(out/f'legacy_{k}.csv')
    H={}
    for prefix,tag in zip('jpbx',['joint','prob','band','extra']):
        H.update({prefix+'_'+n:t for n,t in load(out/f'{tag}_{k}.npz').items()})
    s=b['s'][b['run']>=3].astype(int)
    tr=b['run'][b['run']>=3]<=4
    te=~tr
    beta=m['label1'].astype(int)
    j=m['written1'].astype(int)
    check(np.array_equal(dec['probe1'][:,0],j),k+' beta readout')
    check(np.array_equal(pred,np.stack([H['j_task'+str(sd)] for sd in SS])),k+' compat')
    def add(n,v,seed=0,sd=0,src='波形识别',tally=False):
        key=(d,mode,src,seed,sd,n)
        hits=int(v if tally else np.sum(v==truth))
        check(key not in claims,str(key))
        claims[key]=(hits,len(truth))
    names=['δ','θ','α','β','γ','46–124Hz']
    probes=['指定频带动作查表','五带统一动作查表','抵消估计增益后β能量查表','抵消估计增益后β模板查表','不变量正向查表','不变量反向查表']
    for md,mode,truth in [('cross','跨录制',s),('later','同录制',s[te])]:
        for t in L[L['mode']==md].itertuples():
            check(t.n==len(truth),k+' query size')
            hits=t.hits
            add(t.name,hits,r,tally=True)
        for z,n in enumerate(['power','temp'],1):
            add(n,H['j_'+md+str(z)],r)
        for legend,arr in [(H['p_labels'],H['p_'+md]),(H['x_'+md+'name'],H['x_'+md]),(['频带复查'+w for w in names+['联合']+['去掉'+u for u in names]],H['b_'+md])]:
            for n,v in zip(legend,arr):add(n,v,r)
        if md=='later':
            A=s[tr];B=j[tr];idx=te;step='1';sel=tr
            for sd,z in zip(SS,pred):add('只读普通CNN输出_'+str(sd),predict(A,z[tr],z[te]),r)
        else:
            A=a['s'].astype(int);B=m['written0'].astype(int);idx=slice(None);step='0';sel=slice(None)
        add('公开β读回查表',predict(A,m['label'+step][sel].astype(int),beta[idx]),r)
        for col,n in enumerate(probes):
            add(n,predict(A,dec['probe'+step][sel,col].astype(int),dec['probe1'][idx,col].astype(int)),r)
        M=counts(A,B,5)
        p=(M+1)/(M.sum(1,keepdims=True)+5)
        if r==SEEDS[0]:
            add('模板计数',M.argmax(0)[j[idx]],src='动作及判决')
            add('模板平滑',p.argmax(0)[j[idx]],src='动作及判决')
        if md=='later':
            for sd,z in zip(SS,pred):
                u=4*j+z.astype(int)
                N=counts(A,u[tr],20)
                joint=(N+1)/(N.sum(1,keepdims=True)+20)
                B0=N.reshape(9,5,4)
                q=(B0.sum(0)+1)/(M.sum(0)[:,None]+4)
                shrink=(p[:,:,None]*(B0+8*q[None])/(M[:,:,None]+8)).reshape(9,20)
                for n,g in [('联合计数',N),('联合平滑',joint),('条件收缩',shrink)]:
                    add(n,g.argmax(0)[u[te]],r,sd,'动作及判决')

def factors(d,r,z,pred,claims):
    # V133/factor133.py. Ground-truth identity of query trials only enters final accuracy.
    a=vars(meta(d,1))
    keep=a['run']>=3
    s=a['s'][keep]
    tr=a['run'][keep]<=4
    te=~tr
    B0,P0,H0=extra.source(z)
    del H0
    P0=P0.reshape(len(z),6,-1)
    def kernel(v):
        x=v.reshape(len(v),-1)
        return extra.gram(x[tr],x[te])
    B=kernel(B0)
    P=kernel(P0)
    U=kernel(P0[:,3])
    R=kernel(P0[:,[0,1,2,4,5]])
    Y=np.eye(9)[s[tr]]
    Y/=Y.sum(0)
    counts=[]
    for sd,h in enumerate(pred,3801):
        A=.1+.9*(h[te,None]==h[None,tr])
        for n,g in [('β',B),('CNN',A),('β与CNN',B*A),('β与带内相位及CNN',B*U*A),('β与其他频段相位及CNN',B*R*A),('原三项联合',B*P*A)]:
            hits=int(((g@Y).argmax(1)==s[te]).sum())
            if n=='原三项联合':
                check(claims[d,'同录制','波形识别',r,0,'β×相位×动作'+str(sd)]==(hits,int(te.sum())),n)
            else:
                claims[d,'同录制','联合拆解',r,sd,n]=(hits,int(te.sum()))

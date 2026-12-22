"""Original numerical kernels. Loaded by engine/core.py with the native channel count."""
def covscore(x,y,z):
    mu=x.mean(0);a=x-mu;t=np.eye(4)[y]-.25
    if len(a)<a.shape[1]:
        k=a@a.T
        P=a.T@linalg.solve(k+np.trace(k)/a.shape[1]*np.eye(len(k)),t,assume_a='pos')
    else:
        k=a.T@a
        P=linalg.solve(k+np.trace(k)/len(k)*np.eye(len(k)),a.T@t,assume_a='pos')
    P/=np.sqrt(np.mean((a@P)**2)).clip(1.e-8)
    return (z-mu)@P,mu,np.ones(len(mu)),P

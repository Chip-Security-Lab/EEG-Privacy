"""Original numerical kernels. Loaded by engine/core.py with the native channel count."""
def norm(z):
    z=z-z.mean(-1,keepdims=True)
    return z/np.sqrt((z*z).mean(-1,keepdims=True)+1.e-6)

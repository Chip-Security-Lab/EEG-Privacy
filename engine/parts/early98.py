"""Original numerical kernels. Loaded by engine/core.py with the native channel count."""
def orth(x):
    u,s,v=linalg.svd(x,full_matrices=False)
    return v[s>s[0]*1e-8]

"""Original numerical kernels. Loaded by engine/core.py with the native channel count."""
def bandnorms(z):
    return np.column_stack([np.sqrt(2)*ep.norms(z[...,lo:hi])for lo,hi in BANDS])

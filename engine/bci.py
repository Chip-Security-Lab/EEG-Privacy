"""Generate the real Fourier representation directly from the BCI IV 2a GDF samples."""
import numpy as np
from scipy import fft
from scipy.io import loadmat

def roundtrip(x):
    # Preserve the numerical precision of the original complete real Fourier basis.
    u=fft.rfft(x.reshape(len(x),22,3,250).transpose(0,2,1,3),axis=-1)/np.sqrt(250)
    c=(u[...,1:-1].real.astype('f8')*np.sqrt(2.)).astype('f4')
    s=(-u[...,1:-1].imag.astype('f8')*np.sqrt(2.)).astype('f4')
    u[...,1:-1]=(c-1j*s)/np.sqrt(np.float32(2))
    return fft.irfft(u,n=250,axis=-1,norm='ortho').transpose(0,2,1,3).reshape(len(x),22,750)

def read_gdf(base,day):
    import mne
    rows=[]
    for j in range(9):
        name=f'A{j+1:02d}'+('E' if day else 'T')
        with mne.io.read_raw_gdf(str(base/'GDF'/(name+'.gdf')),preload=False,verbose='ERROR') as r:
            assert r.info['sfreq']==250.
            events=r.annotations.description
            onset=np.rint(r.annotations.onset*250).astype(int)
            cue=onset[np.isin(events,['769','770','771','772','783'])]
            starts=onset[events=='768']
            bad=onset[events=='1023']
            assert len(cue)==len(starts)==288 and np.all(cue==starts+500)
            keep=~np.isin(starts,bad)
            t=cue[keep]+125
            x=r.get_data(picks=list(range(22)))[:,t[:,None]+np.arange(750)].transpose(1,0,2)
        y=loadmat(base/'Ground_Truth_Labels'/(name+'.mat'))['classlabel'].ravel().astype(int)-1
        rows.append((roundtrip((x*1e6).astype('f4')),np.full(len(t),j),y[keep],np.flatnonzero(keep)//48+1))
    return tuple(np.concatenate(k)for k in zip(*rows))

from pathlib import Path
import json
import sys
import abtem
import numpy as np
from abtem.core.energy import energy2wavelength
abtem.config.set({'antialias.cutoff': 2/3, 'antialias.taper': 0.0, 'fft': 'numpy', 'diagnostics.progress_bar': False})
root=Path(sys.argv[1])
results={}
for name in ('carbon','silicon','silicon-tilted'):
    v=np.fromfile(root/f'{name}-potential.f32',dtype='<f4').reshape(-1,64,64)*1e10
    # abTEM array axes are x,y; exported arrays are rows y, columns x.
    tilt=(-3.,2.) if name=='silicon-tilted' else (0.,0.)
    ref=abtem.PlaneWave(energy=200e3,gpts=64,sampling=.5,tilt=tilt).multislice(abtem.PotentialArray(v,slice_thickness=2.5,sampling=.5)).compute().array
    # abTEM T-P places its projected slice at its entrance; temtwin uses slice midplanes.
    # Backpropagate half a slice to compare waves in the same plane.
    k=np.fft.fftfreq(64,.5)
    prop=np.exp(1j*1.25*(np.pi*energy2wavelength(200e3)*(k[:,None]**2+k[None,:]**2)
        +2*np.pi*(k[:,None]*np.tan(tilt[0]/1000)+k[None,:]*np.tan(tilt[1]/1000))))
    ref=np.fft.ifft2(np.fft.fft2(ref)*prop)
    got=np.fromfile(root/f'{name}-wave.c64',dtype='<c8').reshape(64,64)
    results[name]={'slices':len(v),'relative_wave_l2':float(np.linalg.norm(got-ref)/np.linalg.norm(ref)), 'relative_intensity_l2':float(np.linalg.norm(abs(got)**2-abs(ref)**2)/np.linalg.norm(abs(ref)**2))}
print(json.dumps(results,indent=2))
assert max(r['relative_intensity_l2'] for r in results.values()) < 1e-4

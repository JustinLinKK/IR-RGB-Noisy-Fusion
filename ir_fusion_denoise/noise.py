"""Fixed display-domain noise model; parameters are in configs/noise_profile.json."""
import numpy as np
def corrupt(image,rng,profile,severity=None):
    index=int(rng.integers(len(profile['profiles']))) if severity is None else profile['severity_indices'][severity]
    spec=profile['profiles'][index];means=np.array(spec['mean']);stds=np.array(spec['std']);x=np.asarray(image,np.float32)
    if x.ndim==2:
        mu=np.interp(x,profile['centers'],means.mean(0));sd=np.interp(x,profile['centers'],stds.mean(0))
    else:
        mu=np.stack([np.interp(x[...,k],profile['centers'],means[k]) for k in range(3)],-1)
        sd=np.stack([np.interp(x[...,k],profile['centers'],stds[k]) for k in range(3)],-1)
    y=np.clip(x+mu+sd*rng.standard_normal(x.shape),0,1)
    return (np.rint(y*255)/255).astype(np.float32)

"""Predeclared fidelity candidate: same model, extra masked RGB MSE supervision."""
from adapt import worker
from adapt.common import PLAN,sha,ROOT
cfg=next(x for x in PLAN['candidates'] if x['name']=='camera_fidelity');assert sha(ROOT/'fidelity_worker.py')==cfg['loss_wrapper_sha256'];base_loss=worker.loss

def fidelity_loss(output,batch,supervision,cfg):
 value,parts=base_loss(output,batch,supervision,cfg);mse=(output.float()[...,16:-16,16:-16]-batch['target'].float()[...,16:-16,16:-16]).square().mean();parts['masked_rgb_mse']=float(mse.detach());return value+cfg['mse_weight']*mse,parts
worker.loss=fidelity_loss
if __name__=='__main__':worker.main()

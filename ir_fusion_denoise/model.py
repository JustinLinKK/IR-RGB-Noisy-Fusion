import torch
from torch import nn
from torch.nn import functional as F
from .backbone import RobustFusion
def box(x,r=5):
 k=2*r+1;return F.avg_pool2d(F.avg_pool2d(x,(1,k),1,(0,r)),(k,1),1,(r,0))

def fusion_prior(rgb,nir):
 # Explicit differentiable HSV-value/guided-filter prior. This is an
 # architectural change, not an unchanged direct-prediction model.
 r=rgb.float();n=nir.float();v=r.amax(1,keepdim=True);unit=torch.where(v>1e-6,r/v.clamp_min(1e-6),torch.ones_like(r));p=unit*(.5*v+.5*n)
 stats=box(torch.cat((n,p,n*n,n*p),1));mn,mp,mnn,mnp=stats[:,:1],stats[:,1:4],stats[:,4:5],stats[:,5:8];a=(mnp-mn*mp)/((mnn-mn*mn).clamp_min(0)+1e-6);ab=box(torch.cat((a,mp-a*mn),1));return (ab[:,:3]*n+ab[:,3:]).clamp(0,1)

class RevisedFusion(nn.Module):
 def __init__(self,variant):
  super().__init__();self.variant=variant;self.backbone=RobustFusion()
 def forward(self,r,n):
  residual=self.backbone(r,n)
  if self.variant=='direct_finetune':return residual
  with torch.autocast(device_type=r.device.type,enabled=False):base=fusion_prior(r,n)
  return base+residual.float()
 def initialize(self,checkpoint):
  ck=torch.load(checkpoint,map_location='cpu',weights_only=False);self.backbone.load_state_dict(ck['model'])
  if self.variant=='residual_joint':nn.init.zeros_(self.backbone.output.weight);nn.init.zeros_(self.backbone.output.bias)

class RefinedFusion(nn.Module):
 def __init__(self):
  super().__init__();self.variant='residual_highres';self.coarse=RevisedFusion('residual_joint');self.detail=nn.Sequential(nn.Conv2d(10,24,3,padding=1),nn.SiLU(),nn.Conv2d(24,24,3,padding=1),nn.SiLU(),nn.Conv2d(24,3,3,padding=1));nn.init.zeros_(self.detail[-1].weight);nn.init.zeros_(self.detail[-1].bias)
 def forward(self,r,n):
  base=self.coarse(r,n);correction=self.detail(torch.cat((r,n,base,r-base),1));return base+correction.float()


class SignalAwareFusion(nn.Module):
 def __init__(self):
  super().__init__();self.base=RefinedFusion();self.restore=nn.Sequential(nn.Conv2d(4,24,3,padding=1),nn.SiLU(),nn.Conv2d(24,24,3,padding=2,dilation=2),nn.SiLU(),nn.Conv2d(24,4,3,padding=1));nn.init.zeros_(self.restore[-1].weight);nn.init.zeros_(self.restore[-1].bias);self.prior_mix=nn.Parameter(torch.zeros(()))
 def forward(self,r,n):
  restored=torch.cat((r,n),1)+.1*torch.tanh(self.restore(torch.cat((r,n),1))).float();r,n=restored[:,:3].clamp(0,1),restored[:,3:].clamp(0,1)
  residual=self.base.coarse.backbone(r,n)
  with torch.autocast(device_type=r.device.type,enabled=False):
   prior=fusion_prior(r,n);rf,nf=r.float(),n.float();v=rf.amax(1,keepdim=True);unit=torch.where(v>1e-6,rf/v.clamp_min(1e-6),torch.ones_like(rf));mean=F.avg_pool2d(F.pad(rf,(2,2,2,2),mode='replicate'),5,1);signal=mean.amax(1,keepdim=True);noise=(rf-mean).square().mean(1,keepdim=True).clamp_min(1e-10).sqrt();confidence=signal/(signal+2*noise+1/255);color=1+confidence*(unit-1);p=color*(.5*v+.5*nf);stats=box(torch.cat((nf,p,nf*nf,nf*p),1));mn,mp,mnn,mnp=stats[:,:1],stats[:,1:4],stats[:,4:5],stats[:,5:8];a=(mnp-mn*mp)/((mnn-mn*mn).clamp_min(0)+1e-6);ab=box(torch.cat((a,mp-a*mn),1));stable=(ab[:,:3]*nf+ab[:,3:]).clamp(0,1);prior=prior+torch.tanh(self.prior_mix)*(stable-prior)
  coarse=prior+residual.float();return coarse+self.base.detail(torch.cat((r,n,coarse,r-coarse),1)).float()

def load(path,device='cuda'):
 checkpoint=torch.load(path,map_location='cpu',weights_only=True)
 arch=checkpoint.get('night_architecture')
 if arch=='signal_aware':model=SignalAwareFusion()
 elif arch=='incumbent' or checkpoint.get('variant')=='residual_highres':model=RefinedFusion()
 else:raise ValueError('Expected a released proposed-fusion checkpoint')
 model.load_state_dict(checkpoint['model'],strict=True)
 return model.to(device).eval(),checkpoint

"""Incumbent-preserving initialization; inference never receives noise/lighting labels."""
from .common import *
from torch import nn
from torch.nn import functional as F
from ir_fusion_denoise.model import RefinedFusion,fusion_prior,box

class SignalAwareFusion(nn.Module):
 def __init__(self):
  super().__init__();self.base=RefinedFusion();self.restore=nn.Sequential(nn.Conv2d(4,24,3,padding=1),nn.SiLU(),nn.Conv2d(24,24,3,padding=2,dilation=2),nn.SiLU(),nn.Conv2d(24,4,3,padding=1));nn.init.zeros_(self.restore[-1].weight);nn.init.zeros_(self.restore[-1].bias);self.prior_mix=nn.Parameter(torch.zeros(()))
 def forward(self,r,n):
  restored=torch.cat((r,n),1)+.1*torch.tanh(self.restore(torch.cat((r,n),1))).float();r,n=restored[:,:3].clamp(0,1),restored[:,3:].clamp(0,1)
  residual=self.base.coarse.backbone(r,n)
  with torch.autocast(device_type=r.device.type,enabled=False):
   prior=fusion_prior(r,n);rf,nf=r.float(),n.float();v=rf.amax(1,keepdim=True);unit=torch.where(v>1e-6,rf/v.clamp_min(1e-6),torch.ones_like(rf));mean=F.avg_pool2d(F.pad(rf,(2,2,2,2),mode='replicate'),5,1);signal=mean.amax(1,keepdim=True);noise=(rf-mean).square().mean(1,keepdim=True).clamp_min(1e-10).sqrt();confidence=signal/(signal+2*noise+1/255);color=1+confidence*(unit-1);p=color*(.5*v+.5*nf);stats=box(torch.cat((nf,p,nf*nf,nf*p),1));mn,mp,mnn,mnp=stats[:,:1],stats[:,1:4],stats[:,4:5],stats[:,5:8];a=(mnp-mn*mp)/((mnn-mn*mn).clamp_min(0)+1e-6);ab=box(torch.cat((a,mp-a*mn),1));stable=(ab[:,:3]*nf+ab[:,3:]).clamp(0,1);prior=prior+torch.tanh(self.prior_mix)*(stable-prior)
  coarse=prior+residual.float();return coarse+self.base.detail(torch.cat((r,n,coarse,r-coarse),1)).float()

def initialize(architecture,device='cpu'):
 ck=torch.load(INCUMBENT,map_location='cpu',weights_only=True)
 if architecture=='incumbent':model=RefinedFusion();model.load_state_dict(ck['model'],strict=True)
 elif architecture=='signal_aware':model=SignalAwareFusion();model.base.load_state_dict(ck['model'],strict=True)
 else:raise ValueError(architecture)
 return model.to(device)

def load(path,device='cpu'):
 ck=torch.load(path,map_location='cpu',weights_only=True);architecture=ck.get('night_architecture','incumbent');model=RefinedFusion() if architecture=='incumbent' else SignalAwareFusion() if architecture=='signal_aware' else None
 if model is None:raise ValueError(architecture)
 model.load_state_dict(ck['model'],strict=True);return model.to(device).eval(),ck

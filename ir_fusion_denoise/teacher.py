"""Frozen published POSTECH teacher with explicit image-coordinate handling."""
import importlib
import sys
import types
import torch
from torch.nn import functional as F
from .io import ROOT
STORE=ROOT/'assets'

class Teacher:
    def __init__(self,device='cuda'):
        name='_robust_postech_net'
        if name not in sys.modules:
            package=types.ModuleType(name);package.__path__=[str(STORE/'vendor/postech/net')]
            package.__package__=name;sys.modules[name]=package
        cls=importlib.import_module(name+'.image_fusion').HSVNet
        self.model=cls().to(device).eval();self.device=device
        ckpt=torch.load(STORE/'vendor/postech/weights/model_image_fusion.pth',map_location='cpu',weights_only=True)
        self.model.load_state_dict(ckpt['model_state_dict'],strict=True)
        self.model.requires_grad_(False)
    @torch.inference_mode()
    def __call__(self,rgb,nir):
        if rgb.shape[0]!=2 or nir.shape[0]!=2:
            raise ValueError('Published teacher requires one synchronized left/right stereo batch, never unrelated scenes')
        h,w=rgb.shape[-2:]
        # Published HSVNet centrally pads but slices from the top-left. External
        # right/bottom padding makes its internal pad zero and prevents an 8px
        # horizontal / 2px vertical shift at 540x720. Reset its cached padder.
        p=(0,(-w)%32,0,(-h)%32)
        r=F.pad(rgb.float().to(self.device),p,mode='replicate')*255
        n=F.pad(nir.float().to(self.device),p,mode='replicate')*255
        self.model.padder=None
        out=self.model(r,n)[...,:h,:w]/255
        if not torch.isfinite(out).all():raise RuntimeError('Non-finite teacher output')
        return out.clamp(0,1)

    @torch.inference_mode()
    def verify(self,rgb,nir):
        a=self(rgb,nir);b=self(rgb,nir)
        h,w=rgb.shape[-2:];p=(0,(-w)%32,0,(-h)%32)
        c=self(F.pad(rgb,p,mode='replicate'),F.pad(nir,p,mode='replicate'))[...,:h,:w]
        diff=float((a-b).abs().max());pad_diff=float((a-c).abs().max())
        if diff>1e-6 or pad_diff>1e-6:raise RuntimeError('Teacher repeatability/padding check failed')
        return {'repeat_max_error':diff,'explicit_padding_max_error':pad_diff,'shape':list(a.shape),
                'precision':'FP32','stereo_batch':2,'coordinate_adapter':'right/bottom pad to multiple of32, reset cached padder, crop to input size',
                'published_weights_strict_loaded':True}

class SinglePairTeacher:
 def __init__(self,device='cuda'):self.teacher=Teacher(device);self.device=device
 @torch.inference_mode()
 def __call__(self,rgb,nir):
  import numpy as np
  r=torch.from_numpy(np.ascontiguousarray(rgb.transpose(2,0,1)[None])).to(self.device)
  n=torch.from_numpy(np.ascontiguousarray(nir[None,None])).to(self.device)
  output=self.teacher(torch.cat((r,r)),torch.cat((n,n)))
  if float((output[0]-output[1]).abs().max())>1e-3:raise RuntimeError('Duplicated teacher pair mismatch')
  return output[0].permute(1,2,0).cpu().numpy()

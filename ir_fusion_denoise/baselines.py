import importlib,sys,types
import cv2,numpy as np,torch
from torch import nn
from torch.nn import functional as F
from .io import tensor
def blend(rgb,nir):return np.clip(.5*rgb+.5*nir[...,None],0,1).astype(np.float32)

def estimated_noise(x):
    if x.ndim==3:x=x[...,0]*.299+x[...,1]*.587+x[...,2]*.114
    x=x[::2,::2];d=(x[:-1,:-1]-x[1:,:-1]-x[:-1,1:]+x[1:,1:])/2
    return max(float(np.median(np.abs(d-np.median(d)))/.67449),1/255)

def guided_filter(guide,rgb,radius=5,eps=1e-6):
    """Classical NIR-guided filtering, matching the teacher's published final operation."""
    def box(a):return cv2.boxFilter(a,-1,(2*radius+1,2*radius+1),normalize=True,borderType=cv2.BORDER_CONSTANT)
    g=guide[...,None];mg=box(guide)[...,None];mp=box(rgb)
    variance=(box(guide*guide)[...,None]-mg*mg).clip(0)
    covariance=box(g*rgb)-mg*mp
    a=covariance/(variance+eps);b=mp-a*mg
    return np.clip(box(a)*g+box(b),0,1).astype(np.float32)

def classical(rgb,nir,spec):
    # Smoothly noise-adaptive strength; uses observed images, never corruption labels.
    r=cv2.bilateralFilter(rgb.astype(np.float32),7,spec['strength']*estimated_noise(rgb),2.)
    n=cv2.bilateralFilter(nir.astype(np.float32),7,spec['strength']*estimated_noise(nir),2.)
    hsv=cv2.cvtColor(r,cv2.COLOR_RGB2HSV)
    # The paper uses independent RGB/NIR brightness weights; constraining their
    # sum to one would give this comparator a different brightness range.
    hsv[...,2]=spec['alpha']*hsv[...,2]+spec['beta']*n
    return guided_filter(n,cv2.cvtColor(hsv,cv2.COLOR_HSV2RGB))

class JointDVN(nn.Module):
    def __init__(self,weights_path,vendor_path):
        super().__init__()
        name='_paper_official_dvn'
        if name not in sys.modules:
            m=types.ModuleType(name);m.__path__=[str(vendor_path)];m.__package__=name;sys.modules[name]=m
        cls=importlib.import_module(name+'.Model_RGB_NIR_Fusion').RGB_NIR_Fusion
        self.net=cls()
        if weights_path is not None:
            d=torch.load(weights_path,map_location='cpu',weights_only=True)
            d=d.get('state_dict',d)
            self.net.load_state_dict({k.removeprefix('module.'):v for k,v in d.items()},strict=True)
    def forward(self,rgb,nir,noise):
        h,w=rgb.shape[-2:];pad=(0,(-w)%4,0,(-h)%4)
        r=F.pad(rgb[:,[2,1,0]],pad,mode='replicate');i=F.pad(nir,pad,mode='replicate')
        # Published DVN has internal restoration; it does not use the external bypass flags.
        out=self.net(r,i)[0]
        return {'rgb':out[0][:,[2,1,0],:h,:w],'rgb_aux':out[1][:,[2,1,0],:h,:w],
                'nir_aux':out[2][...,:h,:w]}

class OriginalDVN:
 def __init__(self,weights_path,vendor_path):self.model=JointDVN(weights_path,vendor_path).cuda().eval().half()
 @torch.inference_mode()
 def __call__(self,rgb,nir):return self.model(tensor(rgb).half(),tensor(nir).half(),None)['rgb'].float().clamp(0,1)

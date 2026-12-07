"""Direct fused-image prediction. No raw-RGB bypass or oracle noise inputs."""
import torch
from torch import nn
from torch.nn import functional as F
ARCH='robust_rgb_nir_fusion_v1'

class Block(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.net=nn.Sequential(nn.Conv2d(channels,channels,3,padding=1,groups=channels),
            nn.Conv2d(channels,channels*2,1),nn.SiLU(),nn.Conv2d(channels*2,channels,1))
        self.scale=nn.Parameter(torch.full((1,channels,1,1),.1))
    def forward(self,x): return x+self.scale*self.net(x)

class Encoder(nn.Module):
    def __init__(self, inputs):
        super().__init__()
        self.stem=nn.Conv2d(inputs,16,3,padding=1)
        self.blocks=nn.ModuleList([nn.Sequential(Block(c),Block(c)) for c in (16,32,64,128)])
        self.down=nn.ModuleList([nn.Conv2d(c,c*2,3,stride=2,padding=1) for c in (16,32,64)])
    def forward(self,x):
        x=self.stem(x); features=[]
        for k,block in enumerate(self.blocks):
            x=block(x);features.append(x)
            if k<len(self.down):x=self.down[k](x)
        return features

class RobustFusion(nn.Module):
    architecture=ARCH
    def __init__(self):
        super().__init__()
        self.rgb_encoder=Encoder(3);self.nir_encoder=Encoder(1)
        self.weight_heads=nn.ModuleList([nn.Sequential(nn.Conv2d(c*3,max(c//4,8),1),nn.SiLU(),
            nn.Conv2d(max(c//4,8),2,1)) for c in (16,32,64,128)])
        self.middle=nn.Sequential(Block(128),Block(128))
        self.decoders=nn.ModuleList([nn.Sequential(nn.Conv2d(a+b,b,1),Block(b),Block(b))
                                    for a,b in ((128,64),(64,32),(32,16))])
        self.output=nn.Conv2d(16,3,3,padding=1)
    def forward(self,rgb,nir,*,return_weights=False):
        """Normalized BCHW inputs -> unclamped BCHW fusion; clamp to [0,1] for display/inference.

        Optional weights describe latent feature mixing, not calibrated sensor confidence.
        """
        if rgb.ndim!=4 or nir.ndim!=4 or rgb.shape[1]!=3 or nir.shape[1]!=1 or rgb.shape[0]!=nir.shape[0] or rgb.shape[-2:]!=nir.shape[-2:]:
            raise ValueError('Expected aligned BCHW RGB(3) and NIR(1) tensors')
        h,w=rgb.shape[-2:];pad=(0,(-w)%8,0,(-h)%8)
        r=self.rgb_encoder(F.pad(rgb,pad,mode='replicate'))
        n=self.nir_encoder(F.pad(nir,pad,mode='replicate'))
        fused=[];weights=[]
        for fr,fn,head in zip(r,n,self.weight_heads):
            a=head(torch.cat((fr,fn,(fr-fn).abs()),1)).float().softmax(1).to(fr.dtype)
            fused.append(a[:,:1]*fr+a[:,1:]*fn);weights.append(a)
        x=self.middle(fused[-1])
        for decoder,skip in zip(self.decoders,reversed(fused[:-1])):
            x=decoder(torch.cat((F.interpolate(x,size=skip.shape[-2:],mode='bilinear',align_corners=False),skip),1))
        output=self.output(x)[...,:h,:w]
        return (output,weights) if return_weights else output

def luminance(x):
    return x[:,0:1]*.299+x[:,1:2]*.587+x[:,2:3]*.114

def ssim(a,b):
    # Valid windows avoid padding-dependent edge statistics.
    ma=F.avg_pool2d(a,7,1);mb=F.avg_pool2d(b,7,1)
    va=(F.avg_pool2d(a*a,7,1)-ma*ma).clamp_min(0)
    vb=(F.avg_pool2d(b*b,7,1)-mb*mb).clamp_min(0)
    cov=F.avg_pool2d(a*b,7,1)-ma*mb
    return (((2*ma*mb+.01**2)*(2*cov+.03**2))/((ma*ma+mb*mb+.01**2)*(va+vb+.03**2))).mean()

def fusion_loss(output,target):
    a=output.float();b=target.float()
    if a.shape!=b.shape:raise ValueError('Fusion target and output must have identical shapes')
    ya,yb=luminance(a),luminance(b)
    pixel=((a-b).square()+1e-6).sqrt().mean()
    structure=1-ssim(ya,yb)
    edge=sum((a1-a2).abs().mean() for a1,a2 in
             ((torch.diff(ya,dim=-1),torch.diff(yb,dim=-1)),(torch.diff(ya,dim=-2),torch.diff(yb,dim=-2))))/2
    return pixel+.2*structure+.1*edge, {'pixel':pixel,'structure':structure,'edge':edge}

@torch.no_grad()
def quality(output,target):
    a=output.float().clamp(0,1);b=target.float();ya,yb=luminance(a),luminance(b)
    return {'psnr':float(-10*torch.log10((a-b).square().mean().clamp_min(1e-12))),
            'ssim':float(ssim(ya,yb)),
            'edge_error':float(sum((torch.diff(ya,dim=d)-torch.diff(yb,dim=d)).abs().mean() for d in (-1,-2))/2)}

def load_model(path,device='cuda'):
    ckpt=torch.load(path,map_location='cpu',weights_only=False)
    if ckpt.get('architecture')!=ARCH:raise ValueError('Checkpoint belongs to an incompatible architecture')
    model=RobustFusion();model.load_state_dict(ckpt['model'],strict=True)
    return model.to(device).eval(),ckpt

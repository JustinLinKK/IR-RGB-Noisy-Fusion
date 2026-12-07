"""Teacher fidelity plus optional training-split box loss through an unchanged detector."""
from .common import *
from torch import nn
from torch.nn import functional as F
from ir_fusion_denoise.backbone import luminance,ssim
from ultralytics import YOLO
from ultralytics.cfg import get_cfg

class FrozenSupervision(nn.Module):
 def __init__(self,device,with_boxes=False):
  super().__init__();det=YOLO(str(DETECTOR)).model.to(device).eval().requires_grad_(False);self.with_boxes=with_boxes
  if with_boxes:det.args=get_cfg(overrides=det.args);self.detector=det
  else:self.features=nn.Sequential(*list(det.model)[:6]).to(device).eval().requires_grad_(False)
 def feature(self,a,b):
  layers=self.detector.model[:6] if self.with_boxes else self.features
  fa=layers(a)
  with torch.no_grad():fb=layers(b)
  scale=fb.detach().abs().mean((1,2,3),keepdim=True).clamp_min(.05);return ((fa-fb).abs()/scale).mean()
 def box_loss(self,output,batch):
  chosen=torch.where(batch['fruit'])[0]
  if not len(chosen):return output.sum()*0
  labels=batch['labels'];mapping=torch.full((len(output),),-1,dtype=torch.long,device=output.device);mapping[chosen]=torch.arange(len(chosen),device=output.device);selected=labels[mapping[labels[:,0].long()]>=0];indices=mapping[selected[:,0].long()]
  detection_batch={'img':output[chosen].clamp(0,1),'batch_idx':indices,'cls':selected[:,1:2],'bboxes':selected[:,2:6]}
  # Every BatchNorm stays in evaluation mode; neither weights nor running buffers change.
  values,_=self.detector.loss(detection_batch);return values.sum()/len(chosen)

def loss(output,batch,supervision,cfg):
 a=output.float()[...,16:-16,16:-16];b=batch['target'].float()[...,16:-16,16:-16];ya,yb=luminance(a),luminance(b);pixel=((a-b).square()+1e-6).sqrt().mean();structure=1-ssim(ya,yb);edges=[]
 for scale in [1,2,4]:
  x=F.avg_pool2d(ya,scale) if scale>1 else ya;y=F.avg_pool2d(yb,scale) if scale>1 else yb
  edges.extend((torch.diff(x,dim=d)-torch.diff(y,dim=d)).abs().mean() for d in [-1,-2])
 edge=torch.stack(edges).mean();chroma=((a-ya)-(b-yb)).abs().mean()
 with torch.autocast(output.device.type,dtype=torch.float16,enabled=output.is_cuda):feature=supervision.feature(a.clamp(0,1),b)
 detection=supervision.box_loss(output.float(),batch) if cfg['box_loss_weight'] else output.sum()*0
 value=pixel+.2*structure+.3*edge+.15*chroma+cfg['feature_weight']*feature+cfg['box_loss_weight']*detection+cfg.get('mse_weight',0.)*(a-b).square().mean()
 return value,{k:float(v.detach()) for k,v in dict(pixel=pixel,structure=structure,edge=edge,chroma=chroma,feature=feature,training_detection=detection).items()}

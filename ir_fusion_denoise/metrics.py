from collections import defaultdict,Counter
from .io import *
from PIL import Image
from torch.nn import functional as F
from .backbone import luminance
def masked_quality(a,b,mask):
 a=tensor(a).float();b=tensor(b).float();m=tensor(mask.astype(np.float32)).bool();ya,yb=luminance(a),luminance(b)
 mse=(a-b).square().mean(1,keepdim=True)[m].mean()
 ma=F.avg_pool2d(ya,7,1);mb=F.avg_pool2d(yb,7,1)
 va=(F.avg_pool2d(ya*ya,7,1)-ma*ma).clamp_min(0);vb=(F.avg_pool2d(yb*yb,7,1)-mb*mb).clamp_min(0);cov=F.avg_pool2d(ya*yb,7,1)-ma*mb
 smap=((2*ma*mb+.0001)*(2*cov+.0009))/((ma*ma+mb*mb+.0001)*(va+vb+.0009))
 support=F.avg_pool2d(m.float(),7,1)>.99999
 ss=float(smap[support].mean()) if support.any() else None
 edges=[]
 for dim in (-1,-2):
  valid=(m[...,1:] & m[...,:-1]) if dim==-1 else (m[...,1:,:]&m[...,:-1,:])
  if valid.any():edges.append((torch.diff(ya,dim=dim)-torch.diff(yb,dim=dim)).abs()[valid].mean())
 return {'mse':float(mse),'psnr':float(-10*torch.log10(mse.clamp_min(1e-12))),'ssim':ss,'edge_error':float(torch.stack(edges).mean()) if edges else None,'valid_pixels':int(m.sum())}

def phash(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()

def predict_batch(model,arrays):
 # Fixed square letterbox for every method and noise case; coordinates returned
 # in the native source frame. Explicit PIL sources establish RGB channel order.
 sources=[Image.fromarray(np.rint(np.clip(a,0,1)*255).astype(np.uint8)) for a in arrays]
 result=model.predict(source=sources,device=0,imgsz=640,conf=.001,iou=.7,half=True,rect=False,verbose=False,batch=16)
 out=[]
 for res in result:
  bs=res.boxes
  out.append([{'class_id':int(c),'score':float(s),'bbox':[float(v) for v in b]} for b,s,c in zip(bs.xyxy.cpu().tolist(),bs.conf.cpu().tolist(),bs.cls.cpu().tolist())])
 return out

def overlap(a,b):
 a=np.asarray(a,dtype=float);b=np.asarray(b,dtype=float).reshape(-1,4)
 if not len(b):return np.zeros(0),np.zeros(0)
 wh=np.maximum(0,np.minimum(a[2:],b[:,2:])-np.maximum(a[:2],b[:,:2]));inter=wh.prod(1);area=np.maximum(0,a[2:]-a[:2]).prod();areas=np.maximum(0,b[:,2:]-b[:,:2]).prod(1)
 return inter/np.maximum(area+areas-inter,1e-12),inter/max(area,1e-12)

def detection(gt,pred,use_ignore=True):
 ids=set(gt);pred={k:sorted(pred.get(k,[]),key=lambda p:-p['score'])[:100] for k in ids};perclass={};total_tp=total_fp=total_gt=ignored_op=0
 for cls,name in enumerate(CLASSES):
  targets={k:[b['bbox'] for b in gt[k]['annotations'] if b['class_id']==cls] for k in sorted(ids)};ngt=sum(map(len,targets.values()));rank=[]
  for k in sorted(ids):
   allbox=[b['bbox'] for b in gt[k]['annotations']];ign=[v['bbox'] for v in gt[k].get('ignore_regions',[])]
   for p in pred[k]:
    if p['class_id']!=cls:continue
    iou,_=overlap(p['bbox'],targets[k]);all_iou,_=overlap(p['bbox'],allbox);_,ioa=overlap(p['bbox'],ign)
    ignored=bool(use_ignore and len(ioa) and ioa.max()>=.5 and (not len(all_iou) or all_iou.max()<.1))
    rank.append((p['score'],k,iou,ignored))
  rank.sort(key=lambda x:-x[0]);aps=[];op=None
  for threshold in np.arange(.5,.951,.05):
   used={k:set() for k in ids};tp=[];fp=[];scores=[];ignored=0
   for score,k,ious,ign in rank:
    best=next((j for j in np.argsort(-ious) if j not in used[k] and ious[j]+1e-9>=threshold),None)
    if best is not None:used[k].add(best);tp.append(1);fp.append(0);scores.append(score)
    elif ign:
     if score>=.25:ignored+=1
    else:tp.append(0);fp.append(1);scores.append(score)
   tp=np.asarray(tp);fp=np.asarray(fp);scores=np.asarray(scores);ct=np.cumsum(tp);cf=np.cumsum(fp)
   rec=ct/max(ngt,1);prec=ct/np.maximum(ct+cf,1)
   ap=float(np.mean([max(prec[rec>=t],default=0.) for t in np.linspace(0,1,101)])) if ngt else None;aps.append(ap)
   if abs(threshold-.5)<1e-8:
    at=scores>=.25;nt=int(tp[at].sum());nf=int(fp[at].sum());op={'tp':nt,'fp':nf,'fn':ngt-nt,'precision':nt/max(nt+nf,1),'recall':nt/max(ngt,1),'ignored_detections':ignored}
  perclass[name]={'gt':ngt,'ap50':aps[0],'map50_95':float(np.mean(aps)) if ngt else None,**op}
  total_tp+=op['tp'];total_fp+=op['fp'];total_gt+=ngt;ignored_op+=op['ignored_detections']
 valid=[v for v in perclass.values() if v['gt']]
 return {'images':len(ids),'gt':total_gt,'map50':float(np.mean([v['ap50'] for v in valid])) if valid else None,'map50_95':float(np.mean([v['map50_95'] for v in valid])) if valid else None,
  'precision25':total_tp/max(total_tp+total_fp,1),'recall25':total_tp/max(total_gt,1),'tp25':total_tp,'fp25':total_fp,'fn25':total_gt-total_tp,'ignored25':ignored_op,'per_class':perclass}

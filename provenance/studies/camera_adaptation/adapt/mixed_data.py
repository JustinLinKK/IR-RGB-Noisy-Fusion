"""Stateless balanced camera-training/public-replay sampler; never reads tune/evaluation pixels."""
from .data import Patches,pixels,transform_boxes,collate
from .common import *
from ir_fusion_denoise.noise import corrupt
class MixedPatches(Patches):
 def __init__(self,cfg):
  super().__init__(cfg);self.camera=lines(ROOT/'camera_cache/manifest.jsonl');self.pool={}
  for r in self.camera:
   assert r['partition']=='train';self.pool.setdefault(r['content'],{}).setdefault(r['condition'],{}).setdefault(r['source_recording'],[]).append(r)
 def __getitem__(self,index):
  g=np.random.default_rng(seed(self.cfg['seed'],'camera_mix',index))
  if g.random()>=self.cfg['own_probability']:
   v=super().__getitem__(index);return (*v,np.ones((1,self.cfg['patch'],self.cfg['patch']),np.float32))
  def choose(seq):return seq[int(g.integers(len(seq)))]
  fruit=g.random()<self.cfg['fruit_probability'];groups=self.pool['fruit' if fruit else 'nonfruit'];groups=groups[choose(sorted(groups))];row=choose(groups[choose(sorted(groups))]);a=pixels(row['cache']);H,W=a.shape[:2];size=self.cfg['patch'];factor=max(float(g.uniform(.85,1.15)),size/min(H,W));h,w=max(size,round(H*factor)),max(size,round(W*factor));interp=cv2.INTER_AREA if factor<1 else cv2.INTER_LINEAR
  data=np.concatenate((cv2.resize(a[:,:,:3],(w,h),interpolation=interp),cv2.resize(a[:,:,3],(w,h),interpolation=interp)[...,None],cv2.resize(a[:,:,4:7],(w,h),interpolation=interp)),2);mask=cv2.resize(a[:,:,7],(w,h),interpolation=cv2.INTER_NEAREST)
  x=y=0
  for attempt in range(12):
   if row['annotations'] and g.random()<.8:
    b=choose(row['annotations'])['bbox'];cx=(b[0]+b[2])*.5*w/W;cy=(b[1]+b[3])*.5*h/H;x=int(np.clip(cx-size/2+g.uniform(-size/5,size/5),0,w-size));y=int(np.clip(cy-size/2+g.uniform(-size/5,size/5),0,h-size))
   else:x=int(g.integers(w-size+1));y=int(g.integers(h-size+1))
   if np.mean(mask[y:y+size,x:x+size]>0)>=.98:break
  a=data[y:y+size,x:x+size].astype(np.float32)/255;m=(mask[y:y+size,x:x+size]>0).astype(np.float32);r,n,t=a[:,:,:3],a[:,:,3],a[:,:,4:];case=index%4
  if case&1:r=corrupt(r,np.random.default_rng(seed('camera-training-noise',index,'rgb')),self.profile)
  if case&2:n=corrupt(n,np.random.default_rng(seed('camera-training-noise',index,'ir')),self.profile)
  rot=int(g.integers(4));flip=bool(g.integers(2))
  def tx(v):
   v=np.rot90(v,rot)
   if flip:v=v[:,::-1]
   return np.ascontiguousarray(v[None] if v.ndim==2 else v.transpose(2,0,1))
  boxes=transform_boxes(row['annotations'],w/W,h/H,x,y,size,rot,flip)
  # Incomplete annotations with ignored secondary objects are fidelity-only supervision.
  detection_supervision=fruit and not row['ignore_regions'] and len(boxes)>0
  return tx(r),tx(n),tx(t),boxes,detection_supervision,tx(m)
def mixed_collate(items):
 batch=collate([x[:5] for x in items]);batch['mask']=torch.from_numpy(np.stack([x[5] for x in items]));return batch

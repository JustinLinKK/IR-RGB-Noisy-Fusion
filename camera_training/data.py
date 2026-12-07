"""Stateless public-only crop sampling with transformed public detection boxes."""
from .common import *
from functools import lru_cache
from torch.utils.data import Dataset
from ir_fusion_denoise.noise import corrupt

@lru_cache(maxsize=96)
def pixels(path):
 with np.load(path,allow_pickle=False) as z:a=z['pixels']
 a.flags.writeable=False;return a

def transform_boxes(annotations,sx,sy,x,y,size,rot,flip):
 output=[]
 for ann in annotations:
  b=np.array(ann['bbox'],dtype=float)*[sx,sy,sx,sy]-[x,y,x,y];b=np.clip(b,0,size)
  if min(b[2]-b[0],b[3]-b[1])<2:continue
  corners=np.array([[b[0],b[1]],[b[2],b[1]],[b[2],b[3]],[b[0],b[3]]])
  for _ in range(rot):corners=np.stack((corners[:,1],size-corners[:,0]),1)
  if flip:corners[:,0]=size-corners[:,0]
  lo=corners.min(0);hi=corners.max(0);output.append([ann['class_id'],*(lo+hi)/2/size,*(hi-lo)/size])
 return np.array(output,dtype=np.float32).reshape(-1,5)

class Patches(Dataset):
 def __init__(self,cfg):
  self.cfg=cfg;self.profile=read(INPUTS['noise_profile']['path']);self.rows=[r for r in lines(CACHE/'manifest.jsonl') if r['split']=='train'];self.groups={}
  for row in self.rows:
   if row['source']=='postech':self.groups.setdefault(row['lighting'],{}).setdefault(row['category'],{}).setdefault(row['group'],[]).append(row)
  self.fruit={c:{light:[r for r in self.rows if r['source']=='openimages_proxy' and r['lighting']==light and any(a['class_id']==c for a in r['annotations'])] for light in ['normal','dim','black']} for c in range(3)}
  assert all(self.fruit[c][light] for c in self.fruit for light in self.fruit[c])
 def __len__(self):return self.cfg['steps']*self.cfg['batch']
 def __getitem__(self,index):
  g=np.random.default_rng(seed(self.cfg['seed'],'patch',index));fruit=g.random()<self.cfg['fruit_probability']
  def choose(seq):return seq[int(g.integers(len(seq)))]
  if fruit:row=choose(self.fruit[int(g.integers(3))][choose(['normal','dim','black'])])
  else:
   d=self.groups[choose(sorted(self.groups))];d=d[choose(sorted(d))];row=choose(d[choose(sorted(d))])
  a=pixels(CACHE/'samples'/f"{row['key']}.npz");H,W=a.shape[:2];size=self.cfg['patch'];factor=max(float(g.uniform(.75,1.25)),size/min(H,W));h,w=max(size,round(H*factor)),max(size,round(W*factor));interp=cv2.INTER_AREA if factor<1 else cv2.INTER_LINEAR;a=np.concatenate((cv2.resize(a[:,:,:3],(w,h),interpolation=interp),cv2.resize(a[:,:,3],(w,h),interpolation=interp)[...,None],cv2.resize(a[:,:,4:],(w,h),interpolation=interp)),2)
  if row['annotations'] and g.random()<.8:
   b=choose(row['annotations'])['bbox'];cx=(b[0]+b[2])*.5*w/W;cy=(b[1]+b[3])*.5*h/H;x=int(np.clip(cx-size/2+g.uniform(-size/4,size/4),0,w-size));y=int(np.clip(cy-size/2+g.uniform(-size/4,size/4),0,h-size))
  else:x=int(g.integers(w-size+1));y=int(g.integers(h-size+1))
  a=a[y:y+size,x:x+size].astype(np.float32)/255;r,n,t=a[:,:,:3],a[:,:,3],a[:,:,4:];case=index%4
  if case&1:r=corrupt(r,np.random.default_rng(seed('overnight-noise',index,'rgb')),self.profile)
  if case&2:n=corrupt(n,np.random.default_rng(seed('overnight-noise',index,'ir')),self.profile)
  rot=int(g.integers(4));flip=bool(g.integers(2))
  def tx(a):
   a=np.rot90(a,rot)
   if flip:a=a[:,::-1]
   return np.ascontiguousarray(a[None] if a.ndim==2 else a.transpose(2,0,1))
  boxes=transform_boxes(row['annotations'],w/W,h/H,x,y,size,rot,flip)
  return tx(r),tx(n),tx(t),boxes,fruit

def collate(items):
 r,n,t,boxes,fruit=zip(*items);targets=[]
 for i,b in enumerate(boxes):
  if len(b):targets.append(np.concatenate((np.full((len(b),1),i,np.float32),b),1))
 labels=np.concatenate(targets,0) if targets else np.empty((0,6),np.float32)
 return {'rgb':torch.from_numpy(np.stack(r)),'nir':torch.from_numpy(np.stack(n)),'target':torch.from_numpy(np.stack(t)),'labels':torch.from_numpy(labels),'fruit':torch.tensor(fruit,dtype=torch.bool)}

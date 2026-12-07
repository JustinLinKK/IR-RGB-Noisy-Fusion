"""Reproduce public and collected-data validation with one released proposed model."""
from .io import *
from .model import load
from .baselines import OriginalDVN,classical
from .noise import corrupt
from .metrics import phash,masked_quality,predict_batch
from .backbone import quality as public_quality
from ultralytics import YOLO
import argparse,logging,time
METHODS=['classical','original_dvn','proposed','rgb_only','ir_only']
def public_seed(*args):return int(hashlib.sha256('|'.join(map(str,args)).encode()).hexdigest()[:15],16)
def canonical(records):
 index={(x['method'],x['noise_case']):x for x in records};return [index[m,c] for c in CASES for m in METHODS]+[index['postech_reference','original']]
@torch.inference_mode()
def main():
 p=argparse.ArgumentParser();p.add_argument('--checkpoint',type=Path,default=ROOT/'assets/weights/proposed.pt');p.add_argument('--domain',choices=['own','public'],default='own');p.add_argument('--dataset',type=Path,default=ROOT/'data/v11');p.add_argument('--public-cache',type=Path,default=ROOT/'data/public/fusion');p.add_argument('--partition',choices=['all','evaluation','tune','train'],default='all');p.add_argument('--output',type=Path,default=ROOT/'runs/validation');p.add_argument('--limit',type=int);p.add_argument('--ids',nargs='+');p.add_argument('--expected-results',type=Path);a=p.parse_args();setup()
 if not torch.cuda.is_available():raise RuntimeError('Exact benchmark replay requires CUDA')
 assets=read(ROOT/'assets/manifest.json');profile=read(ROOT/'configs/noise_profile.json');release=read(ROOT/'provenance/release.json')
 for item in assets['weights']:assert sha(ROOT/item['path'])==item['sha256'],item['path']
 splits={x['id']:x for x in lines(ROOT/'configs/camera_split.jsonl')};rows=lines(a.dataset/'pairs.jsonl') if a.domain=='own' else lines(ROOT/'configs/public_validation_manifest.jsonl');allcount=len(rows)
 if a.domain=='own' and a.partition!='all':rows=[x for x in rows if splits[x['id']]['partition']==a.partition]
 if a.ids:
  wanted=set(a.ids);rows=[x for x in rows if x['id'] in wanted];assert len(rows)==len(wanted),'Unknown pair ID'
 if a.limit:rows=rows[:a.limit]
 freeze={'domain':a.domain,'partition':a.partition if a.domain=='own' else 'public_validation','weights':assets['weights'],'noise_profile_sha256':sha(ROOT/'configs/noise_profile.json'),'split_sha256':sha(ROOT/'configs/camera_split.jsonl'),'detector_batch':8,'methods':METHODS,'cases':CASES,'proposed_sha256':sha(a.checkpoint)};fp=a.output/'freeze.json'
 if fp.exists():assert read(fp)==freeze,'Cannot resume changed experiment'
 else:write(fp,freeze)
 model,_=load(a.checkpoint,'cuda');dvn=OriginalDVN(ROOT/'assets/weights/dvn_original.pth',ROOT/'assets/vendor/dvn/model');det=YOLO(str(ROOT/'assets/weights/fruit3_detector.pt'));assert det.names==dict(enumerate(CLASSES));from ultralytics.utils import LOGGER;LOGGER.setLevel(logging.ERROR);started=time.time();checks=[]
 for idx,row in enumerate(rows):
  path=a.output/('own_results' if a.domain=='own' else 'public_results')/(row['id']+'.json')
  if a.domain=='own':
   for key,hkey in [('rgb','rgb'),('nir','ir'),('valid_mask','valid')]:assert sha(a.dataset/row[key])==row['image_hashes'][hkey]
   assert sha(a.dataset/row['postech_reference'])==row['reference_sha256'];r=image(a.dataset/row['rgb']).astype(np.float32)/255;n=image(a.dataset/row['nir'],True).astype(np.float32)/255;t=image(a.dataset/row['postech_reference']).astype(np.float32)/255;mask=image(a.dataset/row['valid_mask'],True)>0;fruit=row['content']=='fruit';light=row['condition'];rs=seed('own-v9-postech-v2-fixed',row['id'],'rgb');ns=seed('own-v9-postech-v2-fixed',row['id'],'ir')
  else:
   file=a.public_cache/'samples'/(row['key']+'.npz');assert sha(file)==row['cache_sha256']
   with np.load(file,allow_pickle=False) as z:v=z['pixels'].astype(np.float32)/255
   r,n,t=v[:,:,:3],v[:,:,3],v[:,:,4:];fruit=row['source']=='openimages_proxy';light={'normal':'normal','dim':'poor_light','black':'no_light'}[row['lighting']];rs=public_seed('public-val',row['id'],'rgb');ns=public_seed('public-val',row['id'],'ir')
  if path.exists():saved=read(path);assert saved['id']==row['id'] and len(saved['results'])==21
  else:
   nr=corrupt(r,np.random.default_rng(rs),profile,'medium');ni=corrupt(n,np.random.default_rng(ns),profile,'medium');arrays=[];records=[]
   for case in range(4):
    ar=nr if case&1 else r;an=ni if case&2 else n;ih={'rgb':phash(ar),'nir':phash(an)}
    for method in METHODS:
     if method=='classical':out=classical(ar,an,{'strength':2.,'alpha':.5,'beta':.5})
     elif method=='original_dvn':out=numpy(dvn(ar,an))
     elif method=='rgb_only':out=ar
     elif method=='ir_only':out=np.repeat(an[...,None],3,axis=-1)
     else:
      with torch.autocast('cuda',dtype=torch.float16):out=numpy(model(tensor(ar),tensor(an)))
     assert out.shape==t.shape and np.isfinite(out).all();q=masked_quality(out,t,mask) if a.domain=='own' else public_quality(tensor(out),tensor(t));arrays.append(out);records.append({'method':method,'noise_case':CASES[case],'quality':q,'input_hashes':ih,'output_pixel_sha256':phash(out),'predictions':[]})
   arrays.append(t);records.append({'method':'postech_reference','noise_case':'original','quality':None,'output_pixel_sha256':phash(t),'predictions':[]})
   if fruit:
    predictions=[]
    for j in range(0,len(arrays),8):
     chunk=arrays[j:j+8];predictions+=predict_batch(det,chunk+[chunk[-1]]*(8-len(chunk)))[:len(chunk)]
    for v,pred in zip(records,predictions):v['predictions']=pred
   saved={'id':row['id'],'content':'fruit' if fruit else 'nonfruit','condition':light,'domain':a.domain,'results':canonical(records)}
   if a.domain=='own':saved.update(partition=splits[row['id']]['partition'],source_group=splits[row['id']]['source_group'],source_hashes=row['image_hashes'],reference_sha256=row['reference_sha256'],origin=row['origin'],quality_category=row.get('quality_category'),crop_variant=bool(row.get('crop_variant_of')))
   else:saved.update(source=row['source'],category=row.get('category'),group=row['group'],annotations=row['annotations'],public_cache_sha256=row['cache_sha256'])
   write(path,saved)
  if a.expected_results:
   expected=read(a.expected_results/(row['id']+'.json'));assert saved==expected,'Exact frozen parity failed: '+row['id']
  checks.append({'id':row['id'],'sha256':sha(path),'exact_parity':bool(a.expected_results)})
  if (idx+1)%25==0 or idx+1==len(rows):write(a.output/'progress.json',{'completed':idx+1,'requested':len(rows),'seconds':time.time()-started});print('EVALUATED',a.domain,idx+1,len(rows),flush=True)
 write(a.output/'verification.json',{'complete':True,'domain':a.domain,'pairs':len(rows),'full_dataset':len(rows)==allcount,'checks':checks})
if __name__=='__main__':main()

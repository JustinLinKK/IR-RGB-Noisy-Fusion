"""Native-resolution camera tuning/evaluation with identical fixed detector and corruption."""
from .common import *
from ir_fusion_denoise.noise import corrupt
from ir_fusion_denoise.io import seed as noise_seed
from ir_fusion_denoise.metrics import masked_quality,phash,predict_batch,detection
from collections import defaultdict
from ultralytics import YOLO
@torch.inference_mode()
def validate_camera(model,tag,checkpoint_sha,partition='tune'):
 require_gpu_window();dest=OUT/'camera_validation'/tag/partition;fp=dest/'summary.json';splitsha=sha(ROOT/'split_manifest.jsonl')
 if fp.exists():
  q=read(fp);assert q['checkpoint_sha256']==checkpoint_sha and q['split_manifest_sha256']==splitsha;return q
 splits={r['id']:r for r in lines(ROOT/'split_manifest.jsonl')};dataset=RELEASE/'data/v11';rows=[r for r in lines(dataset/'pairs.jsonl') if splits[r['id']]['partition']==partition];anns={r['id']:r for r in lines(dataset/'annotations.jsonl')};profile=read(INPUTS['noise_profile']['path']);model.eval();det=YOLO(str(DETECTOR));assert det.names==dict(enumerate(CLASSES));quality=defaultdict(list);pred=defaultdict(dict);gt=defaultdict(dict)
 from ultralytics.utils import LOGGER
 import logging
 LOGGER.setLevel(logging.ERROR)
 for index,row in enumerate(rows):
  require_gpu_window();path=dest/'pairs'/f"{row['id']}.json"
  if path.exists():q=read(path);assert q['checkpoint_sha256']==checkpoint_sha
  else:
   r=image(dataset/row['rgb']).astype(np.float32)/255;n=image(dataset/row['nir'],True).astype(np.float32)/255;t=image(dataset/row['postech_reference']).astype(np.float32)/255;m=image(dataset/row['valid_mask'],True)>0;nr=corrupt(r,np.random.default_rng(noise_seed('own-v9-postech-v2-fixed',row['id'],'rgb')),profile,'medium');ni=corrupt(n,np.random.default_rng(noise_seed('own-v9-postech-v2-fixed',row['id'],'ir')),profile,'medium');out=[];records=[]
   for case in range(4):
    ar=nr if case&1 else r;an=ni if case&2 else n
    with torch.autocast('cuda',dtype=torch.float16):v=numpy(model(tensor(ar),tensor(an)))
    out.append(v);records.append({'noise_case':CASES[case],'quality':masked_quality(v,t,m) if row['content']=='nonfruit' else None,'input_hashes':{'rgb':phash(ar),'nir':phash(an)},'output_pixel_sha256':phash(v)})
   if row['content']=='fruit':
    pp=predict_batch(det,out+[out[-1]]*4)[:4]
    for v,b in zip(records,pp):v['predictions']=b
   q={'id':row['id'],'checkpoint_sha256':checkpoint_sha,'results':records};write(path,q)
  for result in q['results']:
   key=row['condition']+'/'+result['noise_case']
   if row['content']=='nonfruit':quality[key].append(result['quality'])
   else:gt[key][row['id']]=anns[row['id']];pred[key][row['id']]=result['predictions']
  if (index+1)%100==0:print('CAMERA_VAL',tag,partition,index+1,len(rows),flush=True)
 qs={k:{m:float(np.mean([v[m] for v in vals if v[m] is not None])) for m in ['psnr','ssim','edge_error']} for k,vals in quality.items()};ds={k:detection(v,pred[k]) for k,v in gt.items()};summary={'tag':tag,'partition':partition,'pairs':len(rows),'checkpoint_sha256':checkpoint_sha,'split_manifest_sha256':splitsha,'detector_sha256':sha(DETECTOR),'nonfruit_cells':qs,'fruit_cells':ds,'nonfruit_macro':{m:float(np.mean([v[m] for v in qs.values()])) for m in ['psnr','ssim','edge_error']},'fruit_macro_map50':float(np.mean([v['map50'] for v in ds.values()]))};write(fp,summary);print('CAMERA_VALIDATED',tag,partition,summary['fruit_macro_map50'],summary['nonfruit_macro'],flush=True);del det;torch.cuda.empty_cache();return summary

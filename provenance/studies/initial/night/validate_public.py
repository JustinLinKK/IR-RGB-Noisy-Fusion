"""Unchanged public evaluator mathematics, now bound to each checkpoint hash."""
from .common import *
from .data import pixels
from ir_fusion_denoise.noise import corrupt
from ir_fusion_denoise.backbone import quality
from ir_fusion_denoise.metrics import predict_batch,detection
from collections import defaultdict
from ultralytics import YOLO
from datetime import datetime

@torch.inference_mode()
def validate(model,tag,checkpoint_sha):
 require_gpu_window();dest=OUT/'public_validation'/f'{tag}.json';manifest_sha=sha(CACHE/'manifest.jsonl')
 if dest.exists():
  saved=read(dest)
  if saved['checkpoint_sha256']!=checkpoint_sha or saved['public_manifest_sha256']!=manifest_sha:raise RuntimeError('Stale public result')
  return saved
 model.eval();profile=read(INPUTS['noise_profile']['path']);rows=[r for r in lines(CACHE/'manifest.jsonl') if r['split']=='val'];cells=defaultdict(list);gts=defaultdict(dict);preds=defaultdict(dict);pending=[];det=YOLO(str(DETECTOR));assert det.names==dict(enumerate(CLASSES))
 from ultralytics.utils import LOGGER
 import logging
 LOGGER.setLevel(logging.ERROR)
 def flush():
  if not pending:return
  predictions=predict_batch(det,[x[3] for x in pending])
  for (group,row,case,arr),pp in zip(pending,predictions):preds[group][row['id']]=pp
  pending.clear()
 cutoff=datetime.fromisoformat(PLAN['freeze_selection_by_utc'].replace('Z','+00:00')).timestamp()
 for index,row in enumerate(rows):
  require_gpu_window()
  if time.time()>=cutoff:raise TimeoutError('Public selection freeze time reached')
  a=pixels(row['cache']).astype(np.float32)/255;r,n,t=a[:,:,:3],a[:,:,3],a[:,:,4:];nr=corrupt(r,np.random.default_rng(seed('public-val',row['id'],'rgb')),profile,'medium');ni=corrupt(n,np.random.default_rng(seed('public-val',row['id'],'ir')),profile,'medium')
  for case in range(4):
   if row['source']=='openimages_proxy' and case not in [0,3]:continue
   ar=nr if case&1 else r;an=ni if case&2 else n
   with torch.autocast('cuda',dtype=torch.float16):out=model(tensor(ar),tensor(an))
   if row['source']=='postech':cells[row['category']+'/'+row['lighting']+'/'+CASES[case]].append(quality(out,tensor(t)))
   else:
    group=row['lighting']+'/'+CASES[case];gts[group][row['id']]={'annotations':row['annotations'],'ignore_regions':[]};pending.append((group,row,case,numpy(out)))
    if len(pending)>=16:flush()
  if (index+1)%100==0:print('PUBLIC_VAL',tag,index+1,len(rows),flush=True)
 flush();means={k:{metric:float(np.mean([v[metric] for v in vals])) for metric in ['psnr','ssim','edge_error']} for k,vals in cells.items()};macro={metric:float(np.mean([v[metric] for v in means.values()])) for metric in ['psnr','ssim','edge_error']};dets={k:detection(gt,preds[k]) for k,gt in gts.items()};ap=float(np.mean([d['map50'] for d in dets.values()]))
 result={'tag':tag,'checkpoint_sha256':checkpoint_sha,'postech_macro':macro,'postech_cells':means,'fruit_macro_map50':ap,'fruit_groups':dets,'detector_sha256':sha(DETECTOR),'public_manifest_sha256':manifest_sha,'own_data_used':False};write(dest,result);print('PUBLIC_VALIDATED',tag,macro,ap,flush=True);del det;torch.cuda.empty_cache();return result

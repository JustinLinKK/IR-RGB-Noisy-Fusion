from pathlib import Path
import json,hashlib,concurrent.futures,cv2,numpy as np,time
import os,shutil,argparse,torch
RELEASE=Path(__file__).resolve().parents[1];ROOT=Path(os.environ.get('IRF_ADAPT_OUTPUT',RELEASE/'runs/camera_adaptation'));ROOT.mkdir(parents=True,exist_ok=True)
p=argparse.ArgumentParser();p.add_argument('--initialize',type=Path,required=True);p.add_argument('--steps',type=int);args=p.parse_args();assert args.initialize.is_file()
for src,dst in [('camera_split.jsonl','split_manifest.jsonl'),('camera_split_audit.json','split_audit.json')]:
 destination=ROOT/dst;source=RELEASE/'configs'/src
 if destination.exists():assert destination.read_bytes()==source.read_bytes(),'Changed split'
 else:shutil.copy2(source,destination)
plan=json.loads((RELEASE/'configs/camera_study.json').read_text())
if args.steps:
 for c in plan['candidates']:c['steps']=args.steps;c['checkpoints']=[args.steps]
if (ROOT/'plan.json').exists():assert json.loads((ROOT/'plan.json').read_text())==plan,'Run exists with another configuration'
else:(ROOT/'plan.json').write_text(json.dumps(plan,indent=2)+'\n')
DATA=RELEASE/'data/v11';CACHE=ROOT/'camera_cache';CACHE.mkdir(exist_ok=True)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
rows=[json.loads(x) for x in (DATA/'pairs.jsonl').read_text().splitlines()];splits={r['id']:r for r in map(json.loads,(ROOT/'split_manifest.jsonl').read_text().splitlines())};anns={r['id']:r for r in map(json.loads,(DATA/'annotations.jsonl').read_text().splitlines())}
def one(row):
 s=splits[row['id']]
 if s['partition']!='train':return None
 dest=CACHE/(row['id']+'.npz');arrays=[]
 for field,channel in [('rgb','rgb'),('nir','ir'),('postech_reference','reference'),('valid_mask','valid')]:
  path=DATA/row[field];expected=row['reference_sha256'] if channel=='reference' else row['image_hashes'][channel];assert sha(path)==expected
  arr=cv2.imread(str(path),cv2.IMREAD_COLOR if channel in ['rgb','reference'] else cv2.IMREAD_GRAYSCALE);assert arr is not None
  if arr.ndim==3:arr=cv2.cvtColor(arr,cv2.COLOR_BGR2RGB)
  else:arr=arr[...,None]
  arrays.append(arr)
 pixels=np.concatenate(arrays,2);assert pixels.shape[2]==8
 if not dest.exists():
  with dest.with_suffix('.tmp').open('wb') as f:np.savez_compressed(f,pixels=pixels)
  dest.with_suffix('.tmp').replace(dest)
 ann=anns.get(row['id'],{});return {'id':row['id'],'cache':str(dest),'cache_sha256':sha(dest),'source':'camera','partition':'train','source_group':s['source_group'],'source_recording':s['source_recording'],'condition':row['condition'],'content':row['content'],'annotations':ann.get('annotations',[]),'ignore_regions':ann.get('ignore_regions',[]),'width':pixels.shape[1],'height':pixels.shape[0]}
start=time.time()
with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:out=[x for x in ex.map(one,rows) if x]
(CACHE/'manifest.jsonl').write_text(''.join(json.dumps(x,sort_keys=True)+'\n' for x in out));(CACHE/'complete.json').write_text(json.dumps({'complete':True,'rows':len(out),'all_source_hashes_checked':True,'split_sha256':sha(ROOT/'split_manifest.jsonl'),'manifest_sha256':sha(CACHE/'manifest.jsonl'),'seconds':time.time()-start},indent=2)+'\n');print('CAMERA_TRAIN_CACHE_READY',len(out),time.time()-start,flush=True)

weights=torch.load(args.initialize,map_location='cpu',weights_only=True);architecture=weights.get('night_architecture','incumbent');initial={'checkpoint':str(args.initialize.resolve()),'checkpoint_sha256':sha(args.initialize),'architecture':architecture,'candidate':'user_public_initialization','step':weights.get('step',0)}
record={'status':'ready_for_camera_adaptation','public_selected':initial,'new_reproduction_run':True}
if (ROOT/'public_handoff.json').exists():assert json.loads((ROOT/'public_handoff.json').read_text())==record,'Initialization changed'
else:(ROOT/'public_handoff.json').write_text(json.dumps(record,indent=2)+'\n')
inputs={name:{'path':str(path),'sha256':sha(path)} for name,path in [('frozen_detector',RELEASE/'assets/weights/fruit3_detector.pt'),('noise_profile',RELEASE/'configs/noise_profile.json'),('camera_manifest',DATA/'pairs.jsonl'),('camera_annotations',DATA/'annotations.jsonl'),('public_manifest',Path(os.environ.get('IRF_PUBLIC_CACHE',RELEASE/'data/public/fusion'))/'manifest.jsonl')]}
if (ROOT/'inputs.json').exists():assert json.loads((ROOT/'inputs.json').read_text())==inputs,'Inputs changed'
else:(ROOT/'inputs.json').write_text(json.dumps(inputs,indent=2)+'\n')

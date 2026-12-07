from camera_training.common import *
from datetime import datetime,timezone
import subprocess,sys,signal
require_gpu_window();jobsdir=OUT/'candidate_specs';jobsdir.mkdir(parents=True,exist_ok=True);initial=read(ROOT/'public_handoff.json')['public_selected'];baseline={**{k:initial[k] for k in ['architecture','checkpoint','checkpoint_sha256']},'candidate':'public_pretrained','step':0};specs=[baseline];active=[];results=[];stop=False
for cfg in PLAN['candidates']:
 p=OUT/'training'/cfg['name']/'candidates.json'
 if p.exists():specs+=read(p)
def requested(signum,frame):
 global stop
 stop=True
 for p,f,path in active:
  if p.poll() is None:p.terminate()
for sig in [signal.SIGTERM,signal.SIGINT]:signal.signal(sig,requested)
def run_jobs(specs):
 queue=[]
 for q in specs:
  p=jobsdir/(q['candidate']+'_'+str(q['step'])+'.json');write(p,q);queue.append(p)
 while queue or active:
  require_gpu_window()
  while queue and len(active)<3 and not stop:
   path=queue.pop(0);f=path.with_suffix('.log').open('ab',buffering=0);p=subprocess.Popen([sys.executable,'-m','camera_training.evaluate_candidate',str(path)],cwd=RELEASE,stdout=f,stderr=subprocess.STDOUT);active.append((p,f,path));print('EVALUATION_STARTED',path.stem,p.pid,flush=True)
  for item in list(active):
   p,f,path=item
   if p.poll() is not None:f.close();results.append({'spec':str(path),'returncode':p.returncode});active.remove(item);print('EVALUATION_ENDED',path.stem,p.returncode,flush=True)
  if stop:queue.clear()
  time.sleep(1)
run_jobs(specs);base=read(OUT/'candidate_evaluations/public_pretrained_0.json');gates=PLAN['gates'];ranked=[]
def light_ap(r,light):return float(np.mean([x['map50'] for k,x in r['fruit_cells'].items() if k.startswith(light+'/')]))
def assess(q):
 p=OUT/'candidate_evaluations'/(q['candidate']+'_'+str(q['step'])+'.json')
 if not p.exists():return None
 x=read(p);c=x['camera_tune'];b=base['camera_tune'];pub=x['public'];pb=base['public'];reasons=[];gain=c['fruit_macro_map50']-b['fruit_macro_map50']
 if gain<gates['own_tune_map50_gain_min']:reasons.append('insufficient_camera_tune_detection_gain')
 for key,limit in [('psnr',gates['own_tune_psnr_max_drop_db']),('ssim',gates['own_tune_ssim_max_drop'])]:
  if c['nonfruit_macro'][key]<b['nonfruit_macro'][key]-limit:reasons.append('camera_tune_'+key+'_regression')
 for light in ['normal','poor_light','no_light']:
  if light_ap(c,light)<light_ap(b,light)-gates['own_tune_lighting_map50_max_drop']:reasons.append('camera_tune_'+light+'_detection_regression')
 if pub['fruit_macro_map50']<pb['fruit_macro_map50']-gates['public_fruit_map50_max_drop']:reasons.append('public_detection_regression')
 for key,limit in [('psnr',gates['public_postech_psnr_max_drop_db']),('ssim',gates['public_postech_ssim_max_drop'])]:
  if pub['postech_macro'][key]<pb['postech_macro'][key]-limit:reasons.append('public_'+key+'_regression')
 nums=[gain,*c['nonfruit_macro'].values(),pub['fruit_macro_map50'],*pub['postech_macro'].values()]
 if not np.isfinite(nums).all():reasons.append('nonfinite_metrics')
 return {**x,'eligible':not reasons,'reasons':reasons,'camera_tune_map50_gain':gain}
ranked=[q for s in specs[1:] if (q:=assess(s)) is not None]
if not any(x['eligible'] for x in ranked) and ranked and not stop:
 source=max(ranked,key=lambda x:(x['camera_tune']['fruit_macro_map50'],x['camera_tune']['nonfruit_macro']['ssim'],x['camera_tune']['nonfruit_macro']['psnr']));b=torch.load(base['checkpoint'],map_location='cpu',weights_only=True)['model'];c=torch.load(source['checkpoint'],map_location='cpu',weights_only=True)['model'];assert b.keys()==c.keys();mixes=[]
 for fraction in PLAN['predeclared_interpolation']['camera_weight_fractions']:
  state={k:(v.float()*(1-fraction)+c[k].float()*fraction).to(v.dtype) if v.is_floating_point() else v.clone() for k,v in b.items()};tag=f'camera_interpolation_{round(fraction*100):03d}';path=OUT/'interpolation'/(tag+'.pt');atomic_torch(path,{'night_architecture':base['architecture'],'model':state,'camera_adapted':True,'interpolation':{'public_checkpoint_sha256':base['checkpoint_sha256'],'camera_checkpoint_sha256':source['checkpoint_sha256'],'camera_fraction':fraction},'config':next(q for q in PLAN['candidates'] if q['name']==source['candidate'])});mixes.append({'candidate':tag,'step':0,'architecture':base['architecture'],'checkpoint':str(path),'checkpoint_sha256':sha(path),'camera_fraction':fraction,'source_candidate':source['candidate'],'source_step':source['step']})
 del b,c,state;run_jobs(mixes);ranked += [q for s in mixes if (q:=assess(s)) is not None]
write(OUT/'candidate_evaluation_jobs.json',results);eligible=[x for x in ranked if x['eligible']];selected=max(eligible,key=lambda x:(x['camera_tune']['fruit_macro_map50'],x['camera_tune']['nonfruit_macro']['ssim'],x['camera_tune']['nonfruit_macro']['psnr'])) if eligible else base
assert not stop,'Interrupted before selection';path=OUT/'selection.json';assert not path.exists(),'Selection already frozen';assert sha(selected['checkpoint'])==selected['checkpoint_sha256'];write(path,{'complete':True,'selected':selected,'camera_adaptation_promoted':bool(eligible),'baseline':base,'candidates':ranked,'gates':gates,'split_manifest_sha256':sha(ROOT/'split_manifest.jsonl'),'evaluation_partition_used':False,'created_utc':datetime.now(timezone.utc).isoformat(),'protocol':'blocked_within_session_adaptation_v1'});print('CAMERA_SELECTION',selected['candidate'],selected['step'],'PROMOTED',bool(eligible),flush=True)

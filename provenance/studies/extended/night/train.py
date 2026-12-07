"""Time-bounded fixed candidate study; invoke only through launch_guard.py."""
from .common import *
from .models import initialize,load
from .data import Patches,collate
from .losses import FrozenSupervision,loss
from .validate_public import validate
from .selection import freeze
from torch.utils.data import DataLoader
from datetime import datetime
import signal,math,traceback,gc

def train_one(cfg):
 directory=OUT/'training'/cfg['name'];directory.mkdir(parents=True,exist_ok=True);done=directory/'complete.json'
 if done.exists():return read(done)['candidates']
 torch.manual_seed(cfg['seed']);assert sha(cfg['initial_checkpoint'])==cfg['initial_checkpoint_sha256'];model,_=load(cfg['initial_checkpoint'],'cuda');supervision=FrozenSupervision('cuda',bool(cfg['box_loss_weight']));opt=torch.optim.AdamW(model.parameters(),lr=cfg['lr'],weight_decay=1e-5);scaler=torch.amp.GradScaler('cuda',init_scale=4096,growth_interval=1000000);step=0;history=[];used=0.;last=directory/'last.pt';source_sha={p.name:sha(p) for p in Path(__file__).parent.glob('*.py')};manifest_sha=sha(CACHE/'manifest.jsonl');stop=False
 if last.exists():
  ck=torch.load(last,map_location='cpu',weights_only=True)
  if ck['config']!=cfg or ck['source_sha256']!=source_sha or ck['public_manifest_sha256']!=manifest_sha:raise RuntimeError('Unsafe resume: configuration/source/data changed')
  model.load_state_dict(ck['model']);opt.load_state_dict(ck['optimizer']);scaler.load_state_dict(ck['scaler']);step=ck['step'];history=ck['history'];used=ck['seconds']
  for state in opt.state.values():
   for k,v in state.items():
    if torch.is_tensor(v) and k!='step':state[k]=v.cuda()
 def requested(signum,frame):
  nonlocal stop
  stop=True
 old_handlers={sig:signal.signal(sig,requested) for sig in [signal.SIGTERM,signal.SIGINT]};start=time.time();cutoff=datetime.fromisoformat(PLAN['new_candidate_training_cutoff_utc'].replace('Z','+00:00')).timestamp()
 def state():return {'night_architecture':cfg['architecture'],'model':model.state_dict(),'step':step,'training_samples_presented':step*cfg['batch'],'config':cfg,'source_sha256':source_sha,'public_manifest_sha256':manifest_sha,'incumbent_sha256':INPUTS['incumbent_checkpoint']['sha256']}
 def checkpoint(evaluate=False):
  if evaluate:
   path=directory/f'step_{step:06d}.pt';atomic_torch(path,state());result=validate(model,cfg['name']+f'_{step:06d}',sha(path));history.append({'candidate':cfg['name'],'architecture':cfg['architecture'],'step':step,'checkpoint':str(path),'checkpoint_sha256':sha(path),'public':result});write(directory/'validation_history.json',history)
  atomic_torch(last,{**state(),'optimizer':opt.state_dict(),'scaler':scaler.state_dict(),'seconds':used+time.time()-start,'history':history});model.train()
 loader=None
 try:
  dataset=Patches(cfg);loader=DataLoader(dataset,batch_size=cfg['batch'],sampler=range(step*cfg['batch'],len(dataset)),num_workers=6,pin_memory=True,persistent_workers=True,prefetch_factor=2,collate_fn=collate);model.train();changed=False
  for batch in loader:
   if stop or step>=cfg['steps'] or time.time()>=cutoff or used+time.time()-start>=cfg['max_seconds']:break
   require_gpu_window();batch={k:v.cuda(non_blocking=True) for k,v in batch.items()};lr=cfg['lr']*(.1+.9*(1+math.cos(math.pi*step/cfg['steps']))/2)
   for group in opt.param_groups:group['lr']=lr
   probe=model.base.detail[-1].weight if hasattr(model,'base') else model.detail[-1].weight
   for retry in range(9):
    opt.zero_grad(set_to_none=True)
    with torch.autocast('cuda',dtype=torch.float16):output=model(batch['rgb'],batch['nir'])
    value,parts=loss(output,batch,supervision,cfg)
    if not torch.isfinite(value):raise RuntimeError('Nonfinite training loss')
    scaler.scale(value).backward();scaler.unscale_(opt)
    try:norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
    except RuntimeError as exc:
     if 'non-finite' not in str(exc) or not any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()):raise
     snapshots=[p.detach().clone() for p in model.parameters()];old_scale=scaler.get_scale();scaler.step(opt);scaler.update();assert all(torch.equal(a,p) for a,p in zip(snapshots,model.parameters())),'Overflow changed weights';del snapshots;assert scaler.get_scale()<old_scale
     with (directory/'amp_overflow_events.jsonl').open('a') as log:log.write(json.dumps({'step':step,'retry':retry,'old_scale':old_scale,'new_scale':scaler.get_scale(),'optimizer_updated':False,'same_public_batch_retried':True})+'\n')
     if retry==8:raise RuntimeError('Persistent nonfinite gradients after AMP backoff')
     continue
    before=probe.detach().clone() if not changed else None;old_scale=scaler.get_scale();scaler.step(opt);scaler.update();assert scaler.get_scale()>=old_scale,'Unexpected skipped finite update'
    if not changed:changed=not torch.equal(before,probe);assert changed,'Optimizer did not update fusion weights';write(directory/'optimizer_verified.json',{'passed':True,'step':step+1,'detector_frozen':all(not x.requires_grad for x in supervision.parameters()),'amp_scale':scaler.get_scale()})
    break
   step+=1
   if step%25==0:
    progress={'candidate':cfg['name'],'step':step,'loss':float(value),'gradient_norm':float(norm),'lr':lr,'parts':parts,'seconds':used+time.time()-start};write(directory/'progress.json',progress);print('TRAIN',json.dumps(progress),flush=True)
   if step in cfg['checkpoints']:checkpoint(True)
   elif step%250==0:checkpoint()
  checkpoint(False)
  if not stop and step and not any(x['step']==step for x in history) and time.time()<datetime.fromisoformat(PLAN['freeze_selection_by_utc'].replace('Z','+00:00')).timestamp()-120:checkpoint(True)
  write(done,{'complete':True,'step':step,'seconds':used+time.time()-start,'stopped_by_signal':stop,'candidates':history});return history
 finally:
  for sig,handler in old_handlers.items():signal.signal(sig,handler)
  if loader is not None:
   iterator=getattr(loader,'_iterator',None)
   if iterator is not None:iterator._shutdown_workers()
  del model,supervision,opt,scaler,loader;gc.collect();torch.cuda.empty_cache()

def main():
 require_gpu_window();setup();check_inputs();OUT.mkdir(parents=True,exist_ok=True)
 if (OUT/'selection.json').exists():print('PUBLIC_SELECTION_ALREADY_FROZEN');return
 baseline_model=initialize('incumbent','cuda').eval();baseline=validate(baseline_model,'incumbent_fixed',sha(INCUMBENT));del baseline_model;torch.cuda.empty_cache();all_candidates=read(ROOT/'seed_candidates.json')
 for cfg in read(ROOT/'candidates.json')['candidates']:
  cutoff=datetime.fromisoformat(PLAN['new_candidate_training_cutoff_utc'].replace('Z','+00:00')).timestamp()
  if time.time()>=cutoff-240:break
  try:all_candidates.extend(train_one(cfg))
  except Exception as exc:
   write(OUT/'failures'/f"{cfg['name']}.json",{'candidate':cfg,'error':repr(exc),'traceback':traceback.format_exc(),'time':time.time()});print('CANDIDATE_FAILED',cfg['name'],repr(exc),flush=True);gc.collect();torch.cuda.empty_cache()
   history=OUT/'training'/cfg['name']/'validation_history.json'
   if history.exists():all_candidates.extend(x for x in read(history) if Path(x['checkpoint']).is_file() and sha(x['checkpoint'])==x['checkpoint_sha256'])
 from .interpolation import candidates as interpolate
 all_candidates.extend(interpolate());result=freeze(baseline,all_candidates);print('PUBLIC_SELECTION',result['selected']['candidate'],result['promoted'],flush=True)
if __name__=='__main__':main()

"""One candidate optimizer process. Its parent deadline guard owns all children."""
from .common import *
from .models import load
from .mixed_data import MixedPatches,mixed_collate
from .losses import FrozenSupervision,loss
from torch.utils.data import DataLoader
from datetime import datetime
import signal,math,argparse,gc

def main():
 p=argparse.ArgumentParser();p.add_argument('name');args=p.parse_args();cfg=next(x for x in PLAN['candidates'] if x['name']==args.name);require_gpu_window();setup();check_inputs();initial=read(ROOT/'public_handoff.json')['public_selected'];assert sha(initial['checkpoint'])==initial['checkpoint_sha256'];directory=OUT/'training'/cfg['name'];directory.mkdir(parents=True,exist_ok=True)
 if (directory/'complete.json').exists():return
 torch.manual_seed(cfg['seed']);model,_=load(initial['checkpoint'],'cuda');architecture=initial['architecture']
 if cfg['trainable_scope']=='detail':
  for name,param in model.named_parameters():param.requires_grad_('detail' in name or name.startswith('restore.') or name=='prior_mix')
 parameters=[p for p in model.parameters() if p.requires_grad];assert parameters;supervision=FrozenSupervision('cuda',bool(cfg['box_loss_weight']));opt=torch.optim.AdamW(parameters,lr=cfg['lr'],weight_decay=1e-5);scaler=torch.amp.GradScaler('cuda',init_scale=4096,growth_interval=1000000);source={p.name:sha(p) for p in Path(__file__).parent.glob('*.py')};binding={'config':cfg,'source_sha256':source,'split_sha256':sha(ROOT/'split_manifest.jsonl'),'camera_manifest_sha256':sha(ROOT/'camera_cache/manifest.jsonl'),'public_manifest_sha256':sha(CACHE/'manifest.jsonl'),'initial_checkpoint_sha256':initial['checkpoint_sha256']};last=directory/'last.pt';step=0;used=0.;saved=[];stop=False
 if last.exists():
  ck=torch.load(last,map_location='cpu',weights_only=True);assert ck['binding']==binding;model.load_state_dict(ck['model']);opt.load_state_dict(ck['optimizer']);scaler.load_state_dict(ck['scaler']);step=ck['step'];used=ck['seconds'];saved=ck['saved']
  for state in opt.state.values():
   for k,v in state.items():
    if torch.is_tensor(v) and k!='step':state[k]=v.cuda()
 def requested(signum,frame):
  nonlocal stop
  stop=True
 for sig in [signal.SIGTERM,signal.SIGINT]:signal.signal(sig,requested)
 start=time.time();cutoff=datetime.fromisoformat(PLAN['training_cutoff_utc'].replace('Z','+00:00')).timestamp();loader=DataLoader(MixedPatches(cfg),batch_size=cfg['batch'],sampler=range(step*cfg['batch'],cfg['steps']*cfg['batch']),num_workers=3,pin_memory=True,persistent_workers=True,collate_fn=mixed_collate,prefetch_factor=2);model.train();changed=False
 def checkpoint(candidate=False):
  state={'night_architecture':architecture,'model':model.state_dict(),'step':step,'binding':binding,'config':cfg,'camera_adapted':True}
  if candidate:
   path=directory/f'step_{step:06d}.pt';atomic_torch(path,state);item={'candidate':cfg['name'],'step':step,'architecture':architecture,'checkpoint':str(path),'checkpoint_sha256':sha(path)}
   if not any(x['step']==step for x in saved):saved.append(item)
  atomic_torch(last,{**state,'optimizer':opt.state_dict(),'scaler':scaler.state_dict(),'seconds':used+time.time()-start,'saved':saved});write(directory/'candidates.json',saved)
 for batch in loader:
  if stop or step>=cfg['steps'] or time.time()>=cutoff or used+time.time()-start>=cfg['max_seconds']:break
  require_gpu_window();batch={k:v.cuda(non_blocking=True) for k,v in batch.items()};lr=cfg['lr']*(.1+.9*(1+math.cos(math.pi*step/cfg['steps']))/2)
  for group in opt.param_groups:group['lr']=lr
  for retry in range(9):
   opt.zero_grad(set_to_none=True)
   with torch.autocast('cuda',dtype=torch.float16):output=model(batch['rgb'],batch['nir'])
   # Invalid geometric support contributes no gradient; target remains the unchanged teacher PNG.
   supervised=output.float()*batch['mask']+batch['target']*(1-batch['mask']);value,parts=loss(supervised,batch,supervision,cfg)
   if not torch.isfinite(value):raise RuntimeError('Nonfinite loss')
   scaler.scale(value).backward();scaler.unscale_(opt)
   if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in parameters):
    old=scaler.get_scale();scaler.step(opt);scaler.update();assert scaler.get_scale()<old
    if retry==8:raise RuntimeError('Persistent nonfinite gradients')
    continue
   norm=torch.nn.utils.clip_grad_norm_(parameters,1.,error_if_nonfinite=True);probe=parameters[-1];before=probe.detach().clone() if not changed else None;old=scaler.get_scale();scaler.step(opt);scaler.update();assert scaler.get_scale()>=old
   if not changed:
    assert not torch.equal(before,probe);changed=True;write(directory/'optimizer_verified.json',{'passed':True,'detector_frozen':all(not p.requires_grad for p in supervision.parameters()),'trainable_parameters':sum(p.numel() for p in parameters),'step':step+1})
   break
  step+=1
  if step%50==0:
   q={'candidate':cfg['name'],'step':step,'seconds':used+time.time()-start,'loss':float(value),'parts':parts,'max_cuda_memory_gb':torch.cuda.max_memory_allocated()/2**30};write(directory/'progress.json',q);print('CAMERA_TRAIN',json.dumps(q),flush=True)
  if step in cfg['checkpoints']:checkpoint(True)
  elif step%250==0:checkpoint()
 if step and not any(x['step']==step for x in saved):checkpoint(True)
 else:checkpoint()
 write(directory/'complete.json',{'complete':not stop,'step':step,'seconds':used+time.time()-start,'stopped_by_signal':stop,'candidates':saved,'detector_sha256_unchanged':sha(DETECTOR)==INPUTS['frozen_detector']['sha256']});iterator=getattr(loader,'_iterator',None)
 if iterator is not None:iterator._shutdown_workers()
 print('CAMERA_TRAIN_COMPLETE',cfg['name'],step,flush=True)
if __name__=='__main__':main()

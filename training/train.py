"""Portable public-only training; never reads v11 images or annotations."""
import argparse,math,signal
from .common import *
from .data import Patches,collate
from .losses import FrozenSupervision,loss
from .validate_public import validate
from ir_fusion_denoise.model import RefinedFusion,SignalAwareFusion,load
from torch.utils.data import DataLoader

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--config',type=Path,default=ROOT/'configs/train_public.json');ap.add_argument('--initialize',choices=['scratch','proposed'],default='scratch');ap.add_argument('--steps',type=int);ap.add_argument('--workers',type=int,default=6);ap.add_argument('--resume',action='store_true');a=ap.parse_args();require_gpu_window();setup();cfg=read(a.config)
 if a.steps:cfg['steps']=a.steps;cfg['checkpoints']=[a.steps]
 manifest=lines(CACHE/'manifest.jsonl');train={x['source']+'/'+x['group'] for x in manifest if x['split']=='train'};val={x['source']+'/'+x['group'] for x in manifest if x['split']=='val'};assert not train&val
 torch.manual_seed(cfg['seed']);OUT.mkdir(parents=True,exist_ok=True);last=OUT/'last.pt';step=0;history=[];stop=False;architecture=cfg.get('architecture','incumbent')
 if a.initialize=='proposed':model,_=load(ROOT/'assets/weights/proposed.pt','cuda')
 else:model=(SignalAwareFusion() if architecture=='signal_aware' else RefinedFusion()).cuda()
 supervision=FrozenSupervision('cuda',bool(cfg['box_loss_weight']));opt=torch.optim.AdamW(model.parameters(),lr=cfg['lr'],weight_decay=1e-5);scaler=torch.amp.GradScaler('cuda',init_scale=4096,growth_interval=1000000);binding={'config':cfg,'manifest_sha256':sha(CACHE/'manifest.jsonl'),'detector_sha256':sha(DETECTOR),'initialization':a.initialize,'noise_profile_sha256':sha(ROOT/'configs/noise_profile.json'),'initial_checkpoint_sha256':sha(ROOT/'assets/weights/proposed.pt') if a.initialize=='proposed' else None,'source_sha256':{str(p.relative_to(ROOT)):sha(p) for p in [*Path(__file__).parent.glob('*.py'),ROOT/'ir_fusion_denoise/model.py',ROOT/'ir_fusion_denoise/backbone.py',ROOT/'ir_fusion_denoise/noise.py']}}
 if a.resume:
  ck=torch.load(last,map_location='cpu',weights_only=True);assert ck['binding']==binding;model.load_state_dict(ck['model']);opt.load_state_dict(ck['optimizer']);scaler.load_state_dict(ck['scaler']);step=ck['step'];history=ck['history']
  for state in opt.state.values():
   for k,v in state.items():
    if torch.is_tensor(v) and k!='step':state[k]=v.cuda()
 elif last.exists():raise RuntimeError('Run exists. Use --resume or a different IRF_TRAIN_OUTPUT.')
 write(OUT/'protocol.json',{**binding,'private_training_or_selection':False,'new_reproduction_training_not_bit_identical_historical_trajectory':True})
 def requested(signum,frame):
  nonlocal stop
  stop=True
 for sig in [signal.SIGTERM,signal.SIGINT]:signal.signal(sig,requested)
 def checkpoint():atomic_torch(last,{'model':model.state_dict(),'night_architecture':architecture,'optimizer':opt.state_dict(),'scaler':scaler.state_dict(),'step':step,'history':history,'binding':binding})
 ds=Patches(cfg);loader=DataLoader(ds,batch_size=cfg['batch'],sampler=range(step*cfg['batch'],len(ds)),num_workers=a.workers,pin_memory=True,collate_fn=collate);model.train()
 for batch in loader:
  if stop or step>=cfg['steps']:break
  batch={k:v.cuda(non_blocking=True) for k,v in batch.items()}
  for group in opt.param_groups:group['lr']=cfg['lr']*(.1+.9*(1+math.cos(math.pi*step/cfg['steps']))/2)
  for retry in range(9):
   opt.zero_grad(set_to_none=True)
   with torch.autocast('cuda',dtype=torch.float16):output=model(batch['rgb'],batch['nir'])
   value,parts=loss(output,batch,supervision,cfg)
   if not torch.isfinite(value):raise RuntimeError('Nonfinite loss')
   scaler.scale(value).backward();scaler.unscale_(opt)
   finite=all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
   if not finite:
    old=scaler.get_scale();scaler.step(opt);scaler.update();assert scaler.get_scale()<old
    if retry==8:raise RuntimeError('Persistent gradient overflow')
    continue
   torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);scaler.step(opt);scaler.update();break
  step+=1
  if step%25==0:print('TRAIN',step,float(value),flush=True)
  if step%250==0:checkpoint()
  if step in cfg['checkpoints']:
   path=OUT/f'step_{step:06d}.pt';atomic_torch(path,{'night_architecture':architecture,'model':model.state_dict(),'step':step,'binding':binding});metrics=validate(model,f'step_{step:06d}',sha(path));history.append({'step':step,'checkpoint':str(path),'public':metrics});write(OUT/'public_history.json',history);model.train();checkpoint()
 checkpoint();write(OUT/'complete.json',{'complete':step==cfg['steps'],'step':step,'stopped':stop,'public_only':True});print('TRAINING_FINISHED',step)
if __name__=='__main__':main()

"""Public-only bounded parameter interpolation, predeclared before v11 review."""
from .common import *
from .models import initialize,load
from .validate_public import validate
from datetime import datetime
import gc

def candidates():
 rows=[x for x in read(ROOT/'seed_candidates.json') if x['architecture']=='signal_aware'];source=max(rows,key=lambda x:(x['public']['fruit_macro_map50'],x['public']['postech_macro']['ssim'],x['public']['postech_macro']['psnr']));assert sha(source['checkpoint'])==source['checkpoint_sha256'];anchor=initialize('signal_aware','cpu').state_dict();trained,_=load(source['checkpoint'],'cpu');other=trained.state_dict();out=[]
 for alpha in [.25,.5,.75]:
  if time.time()>=datetime.fromisoformat(PLAN['freeze_selection_by_utc'].replace('Z','+00:00')).timestamp()-150:break
  name=f'signal_interpolation_{round(alpha*100):03d}';dest=OUT/'training'/name/'model.pt';state={k:(a*(1-alpha)+other[k]*alpha) if a.is_floating_point() else a for k,a in anchor.items()};atomic_torch(dest,{'night_architecture':'signal_aware','model':state,'interpolation':{'trained_fraction':alpha,'source_sha256':source['checkpoint_sha256'],'incumbent_sha256':sha(INCUMBENT)},'step':0});model,_=load(dest,'cuda');result=validate(model,name,sha(dest));row={'candidate':name,'architecture':'signal_aware','step':0,'checkpoint':str(dest),'checkpoint_sha256':sha(dest),'public':result,'parameter_interpolation':{'trained_fraction':alpha,'source_candidate':source['candidate'],'source_checkpoint_sha256':source['checkpoint_sha256'],'optimizer_updates':0}};out.append(row);write(dest.parent/'complete.json',{'complete':True,'candidates':[row]});del model;gc.collect();torch.cuda.empty_cache()
 return out

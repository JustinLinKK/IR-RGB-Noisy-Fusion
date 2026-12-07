"""Public-only promotion with the released incumbent as the guard reference."""
from .common import *
def lighting_ap(result,light):return float(np.mean([v['map50'] for k,v in result['fruit_groups'].items() if k.startswith(light+'/')]))
def assess(result,baseline):
 gates=PLAN['selection'];reasons=[];a=result['postech_macro'];b=baseline['postech_macro'];delta=result['fruit_macro_map50']-baseline['fruit_macro_map50']
 if delta<gates['public_fruit_macro_map50_min_improvement']:reasons.append('insufficient_public_detection_gain')
 if a['psnr']<b['psnr']-gates['public_postech_mean_psnr_max_drop_db']:reasons.append('public_psnr_regression')
 if a['ssim']<b['ssim']-gates['public_postech_mean_ssim_max_drop']:reasons.append('public_ssim_regression')
 for light in ['normal','dim','black']:
  tolerance=gates['public_fruit_normal_map50_max_drop'] if light=='normal' else gates['public_fruit_dim_or_black_map50_max_drop']
  if lighting_ap(result,light)<lighting_ap(baseline,light)-tolerance:reasons.append('public_'+light+'_detection_regression')
 numbers=[delta,a['psnr'],a['ssim'],*[lighting_ap(result,x) for x in ['normal','dim','black']]]
 if not np.isfinite(numbers).all():reasons.append('nonfinite_public_metrics')
 return {'eligible':not reasons,'reasons':reasons,'fruit_macro_gain':delta}

def freeze(baseline,candidates):
 ranked=[]
 for row in candidates:ranked.append({**row,**assess(row['public'],baseline)})
 eligible=[x for x in ranked if x['eligible']]
 if eligible:selected=max(eligible,key=lambda x:(x['public']['fruit_macro_map50'],x['public']['postech_macro']['ssim'],x['public']['postech_macro']['psnr']))
 else:selected={'candidate':'incumbent','architecture':'incumbent','checkpoint':str(INCUMBENT),'checkpoint_sha256':sha(INCUMBENT),'public':baseline,'eligible':True,'reasons':[]}
 assert sha(selected['checkpoint'])==selected['checkpoint_sha256']
 result={'complete':True,'selected':selected,'promoted':bool(eligible),'candidates':ranked,'incumbent_public':baseline,'gates':PLAN['selection'],'own_data_used_for_training_or_selection':False,'frozen_at_unix':time.time()};dest=OUT/'selection.json'
 if dest.exists():raise RuntimeError('Selection is already frozen; never overwrite using private results')
 write(dest,result);return result

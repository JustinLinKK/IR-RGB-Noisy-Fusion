"""Transfer validation only after public selection is irreversibly frozen."""
from .common import *
from .models import load
from ir_fusion_denoise.noise import corrupt
from ir_fusion_denoise.io import seed as noise_seed
from ir_fusion_denoise.metrics import phash,masked_quality,predict_batch
from ultralytics import YOLO
import copy,logging

@torch.inference_mode()
def main():
 check_inputs();selection=read(OUT/'selection.json');assert selection['complete'] and selection['own_data_used_for_training_or_selection'] is False;selected=selection['selected'];assert sha(selected['checkpoint'])==selected['checkpoint_sha256'];dataset=RELEASE/'data/v11';baseline=Path(PLAN['baseline_results']);basefreeze=read(baseline/'own_freeze.json');assert basefreeze['detector_sha256']==sha(DETECTOR);assert basefreeze['annotation_sha256']==sha(dataset/'annotations.jsonl');assert basefreeze['noise_profile_sha256']==sha(INPUTS['noise_profile']['path']);certificate=read(dataset/'provenance/finalization_20261206/relocation.json');assert certificate['original_manifest_sha256']==basefreeze['own_manifest_sha256'] and certificate['current_manifest_sha256']==sha(dataset/'pairs.jsonl')
 dest=OUT/'own_validation';freeze={'public_selection_sha256':sha(OUT/'selection.json'),'selected_checkpoint_sha256':selected['checkpoint_sha256'],'v11_manifest_sha256':sha(dataset/'pairs.jsonl'),'annotations_sha256':sha(dataset/'annotations.jsonl'),'detector_sha256':sha(DETECTOR),'baseline_freeze_sha256':sha(baseline/'own_freeze.json'),'noise_profile_sha256':sha(INPUTS['noise_profile']['path']),'noise_namespace':'own-v9-postech-v2-fixed','new_method':'joint_overnight','promoted':selection['promoted'],'selection_preceded_private_validation':True,'detector_batch':8}
 fp=dest/'freeze.json'
 if fp.exists():assert read(fp)==freeze,'Cannot resume changed evaluation'
 else:write(fp,freeze)
 if selection['promoted']:
  require_gpu_window();setup();model,_=load(selected['checkpoint'],'cuda');detector=YOLO(str(DETECTOR));assert detector.names==dict(enumerate(CLASSES));from ultralytics.utils import LOGGER;LOGGER.setLevel(logging.ERROR)
 profile=read(INPUTS['noise_profile']['path']);rows=lines(dataset/'pairs.jsonl');start=time.time();checked=0
 for index,row in enumerate(rows):
  prior=read(baseline/'own_results'/f"{row['id']}.json");assert prior['source_hashes']==row['image_hashes'];assert prior['reference_sha256']==row['reference_sha256']
  for key,hkey in [('rgb','rgb'),('nir','ir'),('valid_mask','valid')]:assert sha(dataset/row[key])==row['image_hashes'][hkey]
  assert sha(dataset/row['postech_reference'])==row['reference_sha256'];path=dest/'own_results'/f"{row['id']}.json"
  if path.exists():
   q=read(path);assert q['source_hashes']==prior['source_hashes'] and q['reference_sha256']==prior['reference_sha256'] and len(q['results'])==23;continue
  if not selection['promoted']:
   new=[{**copy.deepcopy(x),'method':'joint_overnight'} for x in prior['results'] if x['method']=='joint_improved'];assert len(new)==4
  else:
   require_gpu_window();rgb=image(dataset/row['rgb']).astype(np.float32)/255;nir=image(dataset/row['nir'],True).astype(np.float32)/255;target=image(dataset/row['postech_reference']).astype(np.float32)/255;mask=image(dataset/row['valid_mask'],True)>0;nr=corrupt(rgb,np.random.default_rng(noise_seed('own-v9-postech-v2-fixed',row['id'],'rgb')),profile,'medium');ni=corrupt(nir,np.random.default_rng(noise_seed('own-v9-postech-v2-fixed',row['id'],'ir')),profile,'medium');outputs=[];new=[]
   for case in range(4):
    ar=nr if case&1 else rgb;an=ni if case&2 else nir;ih={'rgb':phash(ar),'nir':phash(an)};old=next(x for x in prior['results'] if x['method']=='joint_improved' and x['noise_case']==CASES[case]);assert ih==old['input_hashes']
    with torch.autocast('cuda',dtype=torch.float16):output=numpy(model(tensor(ar),tensor(an)))
    assert output.shape==target.shape and np.isfinite(output).all();outputs.append(output);new.append({'method':'joint_overnight','noise_case':CASES[case],'quality':masked_quality(output,target,mask),'input_hashes':ih,'output_pixel_sha256':phash(output)})
   predictions=predict_batch(detector,outputs+[outputs[-1]]*4)[:4]
   for value,prediction in zip(new,predictions):value['predictions']=prediction
   if index%40==0:
    for case in [0,3]:png(dest/'examples'/row['id']/f'joint_overnight_{CASES[case]}.png',outputs[case])
  result=copy.deepcopy(prior);result['results']+=new;write(path,result);checked+=1
  if (index+1)%100==0:write(dest/'progress.json',{'completed':index+1,'total':len(rows),'seconds':time.time()-start});print('OWN_VALIDATED',index+1,len(rows),flush=True)
 write(dest/'complete.json',{'complete':True,'pairs':len(rows),'new_records_this_run':checked,'promoted':selection['promoted'],'baseline_records_unchanged':True,'all_source_mask_reference_hashes_checked':True,'selection_sha256':sha(OUT/'selection.json'),'seconds':time.time()-start})
if __name__=='__main__':main()

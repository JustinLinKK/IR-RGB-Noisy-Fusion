"""Final native GPU replay of the versioned release, inside the deadline guard."""
from .common import *
from ir_fusion_denoise.noise import corrupt
from ir_fusion_denoise.io import seed as noise_seed
from ir_fusion_denoise.metrics import phash,masked_quality,predict_batch
from ultralytics import YOLO
import importlib.util,subprocess

@torch.inference_mode()
def main():
 require_gpu_window();setup();check_inputs();destination=Path(PLAN['publication']);delivery=read(destination/'delivery.json');selection=read(OUT/'selection.json');assert sha(destination/'model.pt')==selection['selected']['checkpoint_sha256'];spec=importlib.util.spec_from_file_location('_overnight_exported_model',destination/'inference/model.py');module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);model,_=module.load(destination/'model.pt','cuda');det=YOLO(str(DETECTOR));dataset=RELEASE/'data/v11';rows=lines(dataset/'pairs.jsonl');chosen=[next(x for x in rows if x['content']=='fruit' and x['condition']=='normal'),next(x for x in rows if x['content']=='fruit' and x['condition']=='no_light' and any(v%2 for v in x['output_size'])),next(x for x in rows if x['content']=='nonfruit' and x['output_size']==[1280,720])];profile=read(INPUTS['noise_profile']['path']);proof=[]
 for row in chosen:
  require_gpu_window();r=image(dataset/row['rgb']).astype(np.float32)/255;n=image(dataset/row['nir'],True).astype(np.float32)/255;t=image(dataset/row['postech_reference']).astype(np.float32)/255;mask=image(dataset/row['valid_mask'],True)>0;nr=corrupt(r,np.random.default_rng(noise_seed('own-v9-postech-v2-fixed',row['id'],'rgb')),profile,'medium');ni=corrupt(n,np.random.default_rng(noise_seed('own-v9-postech-v2-fixed',row['id'],'ir')),profile,'medium');expected={x['noise_case']:x for x in read(OUT/'own_validation/own_results'/f"{row['id']}.json")['results'] if x['method']=='joint_overnight'};outputs=[]
  for case in range(4):
   ar=nr if case&1 else r;an=ni if case&2 else n
   with torch.autocast('cuda',dtype=torch.float16):out=numpy(model(tensor(ar),tensor(an)))
   assert phash(out)==expected[CASES[case]]['output_pixel_sha256'];assert masked_quality(out,t,mask)==expected[CASES[case]]['quality'];outputs.append(out)
  predictions=predict_batch(det,outputs+[outputs[-1]]*4)[:4]
  for case in range(4):assert predictions[case]==expected[CASES[case]]['predictions'],(row['id'],case,'detector reproduction')
  proof.append({'id':row['id'],'dimensions':row['output_size'],'four_noise_cases_exact':True,'quality_and_detector_results_exact':True})
  if len(proof)==1:
   actual=destination/'verification/cli.png';subprocess.run([sys.executable,str(destination/'inference/predict.py'),'--rgb',str(dataset/row['rgb']),'--ir',str(dataset/row['nir']),'--output',str(actual)],check=True);assert np.array_equal(image(actual),np.rint(outputs[0]*255).astype(np.uint8))
 write(destination/'verification/native_replay.json',{'status':'passed','pairs':proof,'standalone_inference_cli_png_exact':True,'checkpoint_sha256':sha(destination/'model.pt'),'no_private_selection':True});delivery['status']='verified';delivery['gpu_verification_required_before_final_completion']=False;write(destination/'delivery.json',delivery);jsonl(destination/'files.jsonl',[{'path':x.relative_to(destination).as_posix(),'sha256':sha(x),'bytes':x.stat().st_size} for x in sorted(destination.rglob('*')) if x.is_file() and x.name!='files.jsonl' and '__pycache__' not in x.parts]);print('FINAL_NATIVE_REPLAY_PASSED',flush=True)
if __name__=='__main__':main()

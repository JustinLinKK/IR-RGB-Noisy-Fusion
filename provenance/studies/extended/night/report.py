"""CPU-only separate scorecards and versioned best-model delivery."""
from .common import *
import subprocess,shutil,ast

def write_inference(destination):
 source=(ROOT/'night/models.py').read_text();tree=ast.parse(source);pieces=[ast.get_source_segment(source,node) for node in tree.body if isinstance(node,(ast.FunctionDef,ast.ClassDef)) and node.name in ['SignalAwareFusion','load']];inference=destination/'inference';inference.mkdir(exist_ok=True)
 header='import torch\nfrom torch import nn\nfrom torch.nn import functional as F\nfrom ir_fusion_denoise.model import RefinedFusion,fusion_prior,box\n\n'
 model_source=header+'\n\n'.join(pieces)+'\n';predict_source=(ROOT/'templates/predict.py').read_text();compile(model_source,'model.py','exec');compile(predict_source,'predict.py','exec');(inference/'model.py').write_text(model_source);(inference/'predict.py').write_text(predict_source)

def main():
 selected=read(OUT/'selection.json');validation=OUT/'own_validation';assert read(validation/'complete.json')['complete'];destination=Path(PLAN['publication']);destination.mkdir(parents=True,exist_ok=True);scores=validation/'scores';environment=os.environ.copy();environment['PYTHONPATH']=str(RELEASE)+os.pathsep+environment.get('PYTHONPATH','');subprocess.run([sys.executable,'-m','ir_fusion_denoise.score','--dataset',str(RELEASE/'data/v11'),'--results',str(validation/'own_results'),'--output',str(scores)],env=environment,check=True)
 def copy_file(source,target):
  target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(source,target);assert sha(source)==sha(target)

 for source in [ROOT/'plan.json',ROOT/'inputs.json',ROOT/'candidates.json',ROOT/'candidate_preparation.json',OUT/'selection.json',validation/'freeze.json',validation/'complete.json']:
  if source.exists():copy_file(source,destination/'provenance'/source.name)
 for sub,source in [('scores',scores),('own_results',validation/'own_results'),('examples',validation/'examples'),('public_validation',OUT/'public_validation'),('training',OUT/'training'),('failures',OUT/'failures'),('source',ROOT/'night'),('stage_logs',ROOT/'stages')]:
  if not source.exists():continue
  for item in source.rglob('*'):
   if item.is_file() and '__pycache__' not in item.parts and item.suffix not in ['.pt','.pth']:copy_file(item,destination/sub/item.relative_to(source))
 checkpoint=Path(selected['selected']['checkpoint']);copy_file(checkpoint,destination/'model.pt');assert sha(destination/'model.pt')==selected['selected']['checkpoint_sha256']
 write_inference(destination)
 ds=lines(scores/'detection_summary.jsonl');qs=lines(scores/'quality_summary.jsonl');D={(x['group'],x['noise_case'],x['method']):x for x in ds};Q={(x['group'],x['noise_case'],x['method']):x for x in qs};methods=['joint_overnight','joint_improved','classical','original_dvn'];report='# Overnight model comparison — December 7, 2026\n\n'+('A new candidate passed the frozen public-only promotion gates.\n' if selected['promoted'] else 'No experimental candidate passed the frozen promotion gates; the previous released model remains the final best.\n')+'\nSelected: '+selected['selected']['candidate']+'. The v11 scores below were computed only after public selection was frozen.\n\n## Fruit detection\n\nSame frozen three-class YOLO; 1,230 main pairs, with 19 reflection diagnostics reported separately. mAP50 (%), higher is better.\n\n| Noise | Light | Overnight selected | Previous release | Classical | Original DVN |\n|---|---|---:|---:|---:|---:|\n'
 for case in CASES:
  for light in ['normal','poor_light','no_light']:report+='| '+case+' | '+light+' | '+' | '.join(f"{100*D['main/'+light,case,m]['map50']:.2f}" for m in methods)+' |\n'
 report+='\n## Nonfruit quality\n\n1,187 pairs; PSNR dB / SSIM against a fixed POSTECH pseudo-reference, higher is better.\n\n| Noise | Light | Overnight selected | Previous release | Classical | Original DVN |\n|---|---|---:|---:|---:|---:|\n'
 for case in CASES:
  for light in ['normal','poor_light','no_light']:report+='| '+case+' | '+light+' | '+' | '.join(f"{Q['nonfruit/'+light,case,m]['psnr']:.2f} / {Q['nonfruit/'+light,case,m]['ssim']:.4f}" for m in methods)+' |\n'
 report+='\nNo-light RGB is synthetic black. POSTECH outputs are model-generated pseudo-references, not physically measured clean targets. The detector is unchanged; public-box supervision updates fusion weights only. Crop variants remain correlated and data quality tiers remain explicit. All four noise cases and all regressions remain in the exported score files.\n\nInference from the paper root: `python revisions/20261207_overnight/inference/predict.py --rgb IMAGE.png --ir IR.png --output FUSED.png`. CPU inference adds `--device cpu`.\n'
 (destination/'RESULTS.md').write_text(report);(RELEASE/'LATEST_RESULTS.md').write_text('# Latest model result\n\n[December 7 overnight comparison](revisions/20261207_overnight/RESULTS.md).\n\n'+('New candidate promoted by frozen public-only gates.' if selected['promoted'] else 'Previous released incumbent retained; no candidate qualified for promotion.')+'\n\n[Selected model](revisions/20261207_overnight/model.pt) · [Selection evidence](revisions/20261207_overnight/provenance/selection.json)\n')
 manifest=[{'path':x.relative_to(destination).as_posix(),'sha256':sha(x),'bytes':x.stat().st_size} for x in sorted(destination.rglob('*')) if x.is_file() and x.name!='files.jsonl'];jsonl(destination/'files.jsonl',manifest);write(destination/'delivery.json',{'status':'delivered_pending_independent_gpu_reproduction_check','promoted':selected['promoted'],'checkpoint_sha256':sha(destination/'model.pt'),'source_pairs':2436,'public_selection_only':True,'baseline_release_preserved':True,'gpu_verification_required_before_final_completion':True});print('VERSIONED_DELIVERY',destination,flush=True)
if __name__=='__main__':main()

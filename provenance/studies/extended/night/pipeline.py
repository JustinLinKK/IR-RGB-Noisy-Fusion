"""One supervised child runs the full study through verified best-model delivery."""
from .common import *
import gc,traceback

def main():
 require_gpu_window();phase='public_training_and_selection'
 try:
  from .train import main as train
  from .evaluate_own import main as evaluate
  from .report import main as report
  from .verify_selected import main as verify
  for phase,action in [('public_training_and_selection',train),('v11_transfer_validation',evaluate),('cpu_scoring_and_delivery',report),('final_native_replay',verify)]:
   require_gpu_window();write(OUT/'pipeline_state.json',{'status':'running','phase':phase,'time':time.time()});print('PIPELINE_PHASE',phase,flush=True);action();gc.collect();torch.cuda.empty_cache()
  destination=Path(PLAN['publication']);assert read(destination/'delivery.json')['status']=='verified';write(OUT/'pipeline_state.json',{'status':'complete','phase':'verified_delivery','time':time.time(),'destination':str(destination),'checkpoint_sha256':sha(destination/'model.pt')});print('OVERNIGHT_PIPELINE_COMPLETE',destination,flush=True)
 except Exception as exc:
  write(OUT/'pipeline_state.json',{'status':'failed','phase':phase,'time':time.time(),'error':repr(exc),'traceback':traceback.format_exc()});raise
if __name__=='__main__':main()

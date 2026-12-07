from pathlib import Path
import sys,os,time,json,hashlib
import numpy as np,torch,cv2
ROOT=Path(__file__).resolve().parents[1]
RELEASE=Path('/mnt/d/IR_Fusion_Denoise_paper')
sys.path.insert(0,str(RELEASE))
from ir_fusion_denoise.io import read,write,sha,image,png,tensor,numpy,jsonl,setup,lines,CLASSES,CASES
INPUTS=read(ROOT/'inputs.json');PLAN=read(ROOT/'plan.json');CACHE=Path('/home/justin/.cache/ir_rgb_fusion/joint_public_revision_20261206');OUT=ROOT/'results';DETECTOR=Path(INPUTS['frozen_detector']['path']);INCUMBENT=Path(INPUTS['incumbent_checkpoint']['path'])
def seed(*args):return int(hashlib.sha256('|'.join(map(str,args)).encode()).hexdigest()[:15],16)
def require_gpu_window():
 from deadline_guard import START,DEADLINE,check_window
 check_window(time.time(),START,DEADLINE)
 if os.environ.get('IRF_OVERNIGHT_GUARDED')!=str(ROOT):raise RuntimeError('CUDA requires launch_guard.py; direct execution is forbidden')
 if float(os.environ.get('IRF_GPU_END','inf'))>DEADLINE:raise RuntimeError('Guard deadline exceeds authorized window')
def atomic_torch(path,value):
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);temp=path.with_name(path.name+'.tmp');torch.save(value,temp);temp.replace(path)
def check_inputs():
 for name,row in INPUTS.items():
  if sha(row['path'])!=row['sha256']:raise RuntimeError('Frozen input changed: '+name)
 return True

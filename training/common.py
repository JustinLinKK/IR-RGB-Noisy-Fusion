from pathlib import Path
import sys,os,time,json,hashlib
import numpy as np,torch,cv2
from ir_fusion_denoise.io import read,write,sha,image,png,tensor,numpy,jsonl,setup,lines,CLASSES,CASES
ROOT=Path(__file__).resolve().parents[1]
CACHE=Path(os.environ.get('IRF_PUBLIC_CACHE',ROOT/'data/public/fusion'))
OUT=Path(os.environ.get('IRF_TRAIN_OUTPUT',ROOT/'runs/public_training'))
DETECTOR=ROOT/'assets/weights/fruit3_detector.pt'
INPUTS={'noise_profile':{'path':str(ROOT/'configs/noise_profile.json')}}
def seed(*args):return int(hashlib.sha256('|'.join(map(str,args)).encode()).hexdigest()[:15],16)
def require_gpu_window():
 # Reproduction runs are user-launched. The original overnight deadline is in provenance.
 if not torch.cuda.is_available():raise RuntimeError('This training/validation command requires CUDA')
def atomic_torch(path,value):
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);temp=path.with_name(path.name+'.tmp');torch.save(value,temp);temp.replace(path)

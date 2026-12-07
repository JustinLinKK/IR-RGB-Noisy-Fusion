"""Reproduce the public YOLO11m recipe and remove the lemon output channel."""
import argparse,copy,json,os
from pathlib import Path
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import torch
from torch import nn
from ultralytics import YOLO
from ir_fusion_denoise.io import ROOT,sha,write

def prune(source,destination):
 detector=YOLO(str(source));model=detector.model;head=model.model[-1]
 if head.nc!=4:raise ValueError('Expected apple/orange/banana/lemon detector')
 for branch in head.cv3:
  old=branch[-1];new=nn.Conv2d(old.in_channels,3,old.kernel_size,old.stride,old.padding,bias=old.bias is not None).to(old.weight)
  with torch.no_grad():new.weight.copy_(old.weight[:3]);new.bias.copy_(old.bias[:3])
  branch[-1]=new
 head.nc=3;head.no=head.reg_max*4+3;model.names={0:'apple',1:'orange',2:'banana'};model.yaml['nc']=3
 destination=Path(destination);destination.parent.mkdir(parents=True,exist_ok=True);detector.save(str(destination));return sha(destination)
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path,default=ROOT/'runs/detector');ap.add_argument('--prune-only',type=Path);ap.add_argument('--device',default='0');a=ap.parse_args();a.output.mkdir(parents=True,exist_ok=True)
 if a.prune_only:print(prune(a.prune_only,a.output/'fruit3_detector.pt'));return
 protocol=json.loads((ROOT/'provenance/detector/training_protocol.json').read_text());cfg=protocol['args'];data=ROOT/'data/public/detector';yaml=a.output/'dataset.yaml';yaml.write_text('path: '+json.dumps(str(data.resolve()))+'\ntrain: images/train\nval: images/val\nnames: [apple, orange, banana, lemon]\n');cfg.update(data=str(yaml),project=str(a.output),device=a.device);torch.set_num_threads(8)
 initial=ROOT/'assets/weights/yolo11m_initial.pt';assert sha(initial)==protocol['initial_sha256'];assert sha(data/'manifest.jsonl')==protocol['dataset_manifest_sha256'];last=a.output/'detector_train/weights/last.pt'
 model=YOLO(str(last if last.exists() else initial));model.train(resume=True) if last.exists() else model.train(**cfg)
 best=a.output/'detector_train/weights/best.pt';digest=prune(best,a.output/'fruit3_detector.pt');write(a.output/'complete.json',{'checkpoint_sha256':digest,'public_only':True,'classes':['apple','orange','banana'],'four_class_training_then_lemon_channel_removal':True,'retrained_checkpoint_is_not_expected_to_be_byte_identical':True})
if __name__=='__main__':main()

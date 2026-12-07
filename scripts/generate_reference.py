import argparse,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from ir_fusion_denoise.io import *
from ir_fusion_denoise.teacher import SinglePairTeacher

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--rgb',required=True);ap.add_argument('--ir',required=True);ap.add_argument('--output',type=Path,required=True);ap.add_argument('--device',default='cuda',choices=['cpu','cuda']);a=ap.parse_args();setup();r=image(a.rgb).astype(np.float32)/255;n=image(a.ir,True).astype(np.float32)/255
 if r.shape[:2]!=n.shape:raise ValueError('Aligned dimensions required')
 png(a.output,SinglePairTeacher(a.device)(r,n));print(a.output)
if __name__=='__main__':main()

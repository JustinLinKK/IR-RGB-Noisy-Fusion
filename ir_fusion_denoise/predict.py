"""Run the released proposed model on one already aligned RGB/IR pair."""
import argparse
from .io import *
from .model import load
@torch.inference_mode()
def main():
 p=argparse.ArgumentParser();p.add_argument('--rgb',required=True);p.add_argument('--ir',required=True);p.add_argument('--output',required=True);p.add_argument('--checkpoint',default=str(ROOT/'assets/weights/proposed.pt'));p.add_argument('--device',choices=['cuda','cpu'],default='cuda');args=p.parse_args();setup();r=image(args.rgb).astype(np.float32)/255;n=image(args.ir,True).astype(np.float32)/255
 if r.shape[:2]!=n.shape:raise ValueError('Aligned RGB and IR must have matching native dimensions')
 model,_=load(args.checkpoint,args.device);rt=torch.from_numpy(np.ascontiguousarray(r.transpose(2,0,1)[None])).to(args.device);nt=torch.from_numpy(np.ascontiguousarray(n[None,None])).to(args.device)
 with torch.autocast(args.device,dtype=torch.float16,enabled=args.device=='cuda'):out=model(rt,nt)
 png(Path(args.output),numpy(out));print(args.output)
if __name__=='__main__':main()

"""Materialize a documented five-image sample, without changing the benchmark."""
import argparse,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from ir_fusion_denoise.io import *
from ir_fusion_denoise.noise import corrupt

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--source',choices=['public','v11'],required=True);ap.add_argument('--id',required=True);ap.add_argument('--output',type=Path,required=True);a=ap.parse_args();profile=read(ROOT/'configs/noise_profile.json')
 if a.source=='v11':
  base=ROOT/'data/v11';row=next(x for x in lines(base/'pairs.jsonl') if x['id']==a.id);r=image(base/row['rgb']).astype(np.float32)/255;n=image(base/row['nir'],True).astype(np.float32)/255;t=image(base/row['postech_reference']).astype(np.float32)/255;rs=seed('own-v9-postech-v2-fixed',row['id'],'rgb');ns=seed('own-v9-postech-v2-fixed',row['id'],'ir')
 else:
  base=ROOT/'data/public/fusion';row=next(x for x in lines(base/'manifest.jsonl') if x['id']==a.id)
  with np.load(base/'samples'/f"{row['key']}.npz",allow_pickle=False) as z:v=z['pixels'].astype(np.float32)/255
  r,n,t=v[:,:,:3],v[:,:,3],v[:,:,4:]
  def public_seed(*items):return int(hashlib.sha256('|'.join(map(str,items)).encode()).hexdigest()[:15],16)
  rs=public_seed('public-val',row['id'],'rgb');ns=public_seed('public-val',row['id'],'ir')
 nr=corrupt(r,np.random.default_rng(rs),profile,'medium');ni=corrupt(n,np.random.default_rng(ns),profile,'medium');a.output.mkdir(parents=True,exist_ok=True)
 for name,x in [('rgb_clean',r),('rgb_noisy',nr),('ir_clean',n),('ir_noisy',ni),('teacher_fusion',t)]:png(a.output/(name+'.png'),x)
 write(a.output/'sample.json',{'id':a.id,'source':a.source,'rgb_noise_seed':rs,'ir_noise_seed':ns,'noise_profile_sha256':sha(ROOT/'configs/noise_profile.json'),'five_images':True,'input_pairs':[['rgb_clean','ir_clean'],['rgb_noisy','ir_clean'],['rgb_clean','ir_noisy'],['rgb_noisy','ir_noisy']],'target':'teacher_fusion','benchmark_noise_grid':'8bit','png_input_roundtrip_exact':True,'benchmark_input_dtype':'float32','clean_means_no_added_noise':True});print(a.output)
if __name__=='__main__':main()

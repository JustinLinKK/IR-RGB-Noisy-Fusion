from camera_training.common import *
from camera_training.models import load
from camera_training.camera_eval import validate_camera
from camera_training.validate_public import validate
import argparse
p=argparse.ArgumentParser();p.add_argument('spec');args=p.parse_args();require_gpu_window();setup();q=read(Path(args.spec));assert sha(q['checkpoint'])==q['checkpoint_sha256'];model,_=load(q['checkpoint'],'cuda');tag=q['candidate']+'_'+str(q.get('step',0));camera=validate_camera(model,tag,q['checkpoint_sha256'],'tune');public=validate(model,tag,q['checkpoint_sha256']);write(OUT/'candidate_evaluations'/(tag+'.json'),{**q,'camera_tune':camera,'public':public});print('CANDIDATE_EVALUATED',tag,flush=True)

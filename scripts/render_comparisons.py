"""Render fixed native-coordinate teacher/DVN/classical/proposed comparisons."""
from pathlib import Path
import argparse,json,sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import torch

def main():
 ap=argparse.ArgumentParser()
 ap.add_argument('--render-only',action='store_true',help='Redraw verified native PNGs without GPU inference.')
 ap.add_argument('--repository',type=Path,default=Path(__file__).resolve().parents[1])
 ap.add_argument('--checkpoint',type=Path)
 ap.add_argument('--records',type=Path)
 ap.add_argument('--selection',type=Path)
 ap.add_argument('--output',type=Path)
 args=ap.parse_args();root=args.repository.resolve();sys.path.insert(0,str(root))
 from ir_fusion_denoise.io import setup,read,lines,image,tensor,numpy,png,sha,seed,CLASSES,CASES
 from ir_fusion_denoise.model import load
 from ir_fusion_denoise.baselines import OriginalDVN,classical
 from ir_fusion_denoise.noise import corrupt
 from ir_fusion_denoise.metrics import phash,overlap
 if not args.render_only:
  setup()
  if not torch.cuda.is_available():raise RuntimeError('CUDA is required to reproduce all released fusion comparators.')
 checkpoint=args.checkpoint or root/'assets/weights/proposed.pt'
 record_root=args.records or root/'results/frozen/own_results'
 spec_path=args.selection or root/'configs/comparison_examples.json'
 output=args.output or root/'docs/comparisons';output.mkdir(parents=True,exist_ok=True)
 spec=read(spec_path);data=root/'data/v11';sources={x['id']:x for x in lines(data/'pairs.jsonl')};anns={x['id']:x for x in lines(data/'annotations.jsonl')};splits={x['id']:x for x in lines(root/'configs/camera_split.jsonl')}
 profile=read(root/'configs/noise_profile.json')
 if args.render_only:
  cached=read(output/'comparison_index.json');assert cached['selection_sha256']==sha(spec_path) and cached['checkpoint_sha256']==sha(checkpoint);cached_rows={(x['id'],x['noise_case']):x for x in cached['entries']}
 else:
  model,_=load(checkpoint,'cuda');dvn=OriginalDVN(root/'assets/weights/dvn_original.pth',root/'assets/vendor/dvn/model')
 methods=['postech_reference','original_dvn','classical','proposed'];names={'postech_reference':'Teacher reference','original_dvn':'Original DVN','classical':'Traditional fusion','proposed':'Proposed ML'}
 labels={'normal':'Normal light','poor_light':'Poor light','no_light':'Black RGB (synthetic)'};case_labels={'original':'No added noise','rgb_noisy':'RGB noise','ir_noisy':'IR noise','both_noisy':'Both sensors noisy'}
 rendered={};ledger=[]
 @torch.inference_mode()
 def infer(example,case):
  ident=example['id'];row=sources[ident];assert splits[ident]['partition']=='evaluation'
  r=image(data/row['rgb']).astype(np.float32)/255;n=image(data/row['nir'],True).astype(np.float32)/255;t=image(data/row['postech_reference']).astype(np.float32)/255
  for key,path in [('rgb',row['rgb']),('ir',row['nir'])]:assert sha(data/path)==row['image_hashes'][key]
  assert sha(data/row['postech_reference'])==row['reference_sha256']
  nr=corrupt(r,np.random.default_rng(seed('own-v9-postech-v2-fixed',ident,'rgb')),profile,'medium');ni=corrupt(n,np.random.default_rng(seed('own-v9-postech-v2-fixed',ident,'ir')),profile,'medium');index=CASES.index(case);ar=nr if index&1 else r;an=ni if index&2 else n
  record=read(record_root/(ident+'.json'));rec={(x['method'],x['noise_case']):x for x in record['results']}
  values={'postech_reference':t,'classical':classical(ar,an,{'strength':2.,'alpha':.5,'beta':.5}),'original_dvn':numpy(dvn(ar,an))}
  with torch.autocast('cuda',dtype=torch.float16):values['proposed']=numpy(model(tensor(ar),tensor(an)))
  for method in methods[1:]:assert phash(values[method])==rec[method,case]['output_pixel_sha256'],(ident,case,method,'frozen output mismatch')
  dest=output/'native'/ident/case;dest.mkdir(parents=True,exist_ok=True);files={}
  for method in methods:
   file=dest/(method+'.png');png(file,values[method]);files[method]={'path':file.relative_to(output).as_posix(),'png_sha256':sha(file),'float_output_sha256':phash(values[method])}
  png(dest/'rgb_input.png',ar);png(dest/'ir_input.png',an)
  entry={'id':ident,'content':row['content'],'condition':row['condition'],'noise_case':case,'source_partition':'evaluation','native_dimensions':[r.shape[1],r.shape[0]],'checkpoint_sha256':sha(checkpoint),'source_rgb_sha256':row['image_hashes']['rgb'],'source_ir_sha256':row['image_hashes']['ir'],'reference_sha256':row['reference_sha256'],'frozen_outputs_match':True,'images':files}
  ledger.append(entry);values={method:image(output/files[method]['path']).astype(np.float32)/255 for method in methods};rendered[ident,case]=(row,values,rec)
  return row,values,rec
 def replay(example,case):
  ident=example['id'];row=sources[ident];entry=cached_rows[ident,case];assert entry['frozen_outputs_match'];values={}
  for method in methods:
   f=entry['images'][method];path=output/f['path'];assert sha(path)==f['png_sha256'];values[method]=image(path).astype(np.float32)/255
  record=read(record_root/(ident+'.json'));rec={(x['method'],x['noise_case']):x for x in record['results']}
  ledger.append(entry);rendered[ident,case]=(row,values,rec);return row,values,rec
 def wrong_class_target(row,box):
  targets=anns[row['id']]['annotations']
  ious,_=overlap(box['bbox'],[b['bbox'] for b in targets])
  if len(ious) and ious.max()>=.5:
   target=targets[int(np.argmax(ious))]
   if target['class_id']!=box['class_id']:return target['class_id']
  return None
 def draw(axes,row,values,rec,case,heading):
  for ax,method in zip(axes,methods):
   ax.imshow(values[method],interpolation='nearest',vmin=0,vmax=1);ax.axis('off')
   title=names[method]
   if method=='postech_reference':title+=' + GT boxes' if row['content']=='fruit' else ' (pseudo-reference)'
   if row['content']=='nonfruit' and method!='postech_reference':
    q=rec[method,case]['quality'];title+=f"\n{q['psnr']:.2f} dB / {q['ssim']:.4f} SSIM"
   if row['content']=='fruit' and method!='postech_reference':
    errors=sorted({CLASSES[t]+' -> '+CLASSES[b['class_id']] for b in rec[method,case]['predictions'] if b['score']>=.25 and (t:=wrong_class_target(row,b)) is not None})
    conflicts=[]
    for gtbox in anns[row['id']]['annotations']:
     classes={b['class_id'] for b in rec[method,case]['predictions'] if b['score']>=.25 and overlap(b['bbox'],[gtbox['bbox']])[0][0]>=.5}
     if gtbox['class_id'] in classes and len(classes)>1:conflicts.append(' / '.join(CLASSES[c] for c in sorted(classes)))
    if conflicts:title+='\nConflicting labels: '+', '.join(conflicts)
    elif errors:title+='\nClass error: '+', '.join(errors)
    elif not any(b['score']>=.25 for b in rec[method,case]['predictions']):title+='\nNo detection >=0.25'
   ax.set_title(heading+'\n'+title,fontsize=11,pad=10)
   if row['content']=='fruit':
    boxes=anns[row['id']]['annotations'] if method=='postech_reference' else rec[method,case]['predictions']
    label_anchors=[]
    for box in boxes:
     target=method=='postech_reference'
     if not target and box['score']<.25:continue
     wrong=None if target else wrong_class_target(row,box)
     x1,y1,x2,y2=box['bbox'];color='#32bd60' if target else ('#ef5350' if wrong is not None else '#00b9ef');ax.add_patch(Rectangle((x1,y1),x2-x1,y2-y1,fill=False,edgecolor=color,linewidth=1.5))
     text=CLASSES[box['class_id']]+(' GT' if target else f" {box['score']:.2f}")
     h,w=values[method].shape[:2];stack=sum(abs(x1-x)<w*.05 and abs(y1-y)<h*.05 for x,y in label_anchors);label_anchors.append((x1,y1))
     near_top=y1<h*.08;offset=-2-12*stack if near_top else 2+12*stack
     ax.annotate(text,(x1,y1),xytext=(0,offset),textcoords='offset points',color='white',fontsize=8,va='top' if near_top else 'bottom',bbox={'facecolor':'black','alpha':.8,'pad':1,'edgecolor':'none'})
 def save(fig,name):
  for ext in ['png','pdf']:fig.savefig(output/(name+'.'+ext),dpi=180)
  plt.close(fig)
 for example in spec['examples']:
  for case in spec['noise_cases']:
   row,values,rec=(replay(example,case) if args.render_only else infer(example,case));h,w=values['proposed'].shape[:2];fig,axes=plt.subplots(1,4,figsize=(18,4.3*h/w+1.6))
   draw(axes,row,values,rec,case,labels[row['condition']]);fig.suptitle(row['content'].capitalize()+' | '+case_labels[case],fontsize=16,y=.99)
   fig.subplots_adjust(left=.015,right=.985,bottom=.10,top=.77,wspace=.035)
   fig.text(.5,.025,'Same native coordinates; no display brightening. '+('Green: recorded GT; cyan: detector prediction; red: wrong class at IoU >=0.5. Confidence >=0.25.' if row['content']=='fruit' else 'Quality uses the fixed teacher pseudo-reference and validity mask.'),ha='center',fontsize=10)
   name=row['content']+'_'+row['condition']+'_'+case;save(fig,name);print('FOUR_METHOD_STRIP',name,flush=True)
 for content in ['fruit','nonfruit']:
  examples=sorted([x for x in spec['examples'] if x['content']==content],key=lambda x:['normal','poor_light','no_light'].index(x['condition']))
  for case in spec['noise_cases']:
   ratios=[rendered[x['id'],case][1]['proposed'].shape[0]/rendered[x['id'],case][1]['proposed'].shape[1] for x in examples]
   fig,axes=plt.subplots(3,4,figsize=(18,4.3*sum(ratios)+3.4),gridspec_kw={'height_ratios':ratios})
   for i,x in enumerate(examples):
    row,values,rec=rendered[x['id'],case];draw(axes[i],row,values,rec,case,labels[x['condition']])
   fig.suptitle('Captured '+content+' | '+case_labels[case],fontsize=17,y=.995);fig.subplots_adjust(left=.015,right=.985,bottom=.045,top=.90,wspace=.035,hspace=.40)
   fig.text(.5,.012,'Green: GT; cyan: prediction; red: wrong class. Black RGB is synthetic; teacher outputs are model-generated references.',ha='center',fontsize=10);save(fig,content+'_'+case+'_lighting_grid')
 result={'selection_sha256':sha(spec_path),'checkpoint_sha256':sha(checkpoint),'columns':methods,'prediction_confidence_threshold':.25,'display_interpolation':'nearest','brightness_adjustment':False,'wrong_class_highlighting':{'color':'red','minimum_iou':0.5,'ground_truth_unchanged':True,'predictions_unchanged':True},'display_source':'verified quantized native PNGs','render_only':args.render_only,'entries':ledger};(output/'comparison_index.json').write_text(json.dumps(result,indent=2)+'\n')
 doc=['# Four-method comparisons','Columns are the no-added-noise POSTECH teacher reference, original DVN, traditional fusion and the proposed ML model. All views share native coordinates and use identical inputs per corruption case. Teacher panels carry the recorded fruit ground-truth boxes; method panels show the same frozen YOLO detector at confidence 0.25. Nonfruit panels show masked PSNR/SSIM. Teacher targets are model-generated pseudo-references; annotations are model-assisted and not human-certified.','The six source IDs were fixed before candidate validation, using prior-release representatives and the native-resolution rule recorded in the selection configuration. They do not select the new checkpoint. The index binds every native output to its frozen prediction record and checkpoint. Black RGB is synthetic, and the camera split shares sessions/specimens.','[Source/output ledger](comparison_index.json)']
 for content in ['fruit','nonfruit']:
  for case in spec['noise_cases']:
   name=content+'_'+case+'_lighting_grid';doc.extend(['## '+content.capitalize()+' — '+case_labels[case],f'![{name}]({name}.png)',f'[PDF]({name}.pdf)'])
 doc+=['## Dark-orange classification failure','The dark fruit row contains an orange, confirmed against original camera RGB frame 495. The model input remains constant-zero RGB plus captured IR. An apple prediction is a classification error, highlighted in red when its box overlaps the orange ground truth at IoU >= 0.5. Ground truth and predictions are unchanged. The separate dark-only apple/banana study removes orange from its stated evaluation population; it does not correct this orange or replace the original three-class scores. See [the dark-only study](../DARK_CLASS_ABLATION.md).','## Individual native-coordinate strips']
 for example in spec['examples']:
  for case in spec['noise_cases']:
   name=example['content']+'_'+example['condition']+'_'+case;doc.append(f"- [{name}]({name}.png)")
 (output/'README.md').write_text('\n\n'.join(doc)+'\n');print('FOUR_METHOD_COMPARISONS_COMPLETE',len(ledger),flush=True)
if __name__=='__main__':main()

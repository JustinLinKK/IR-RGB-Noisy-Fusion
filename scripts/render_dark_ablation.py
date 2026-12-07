"""Render the fixed apple/banana examples from actual Jetson images and predictions."""
from pathlib import Path
import argparse,gzip,json,hashlib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
from PIL import Image

NAMES=['apple','orange','banana']
METHODS=['postech_clean_reference','original_dvn','classical','proposed']
TITLES=['Teacher + GT','Original DVN','Traditional fusion','Proposed ML']
CASES=['original','rgb_noisy','ir_noisy','both_noisy']
CASE_NAMES={'original':'No added noise','rgb_noisy':'RGB noise','ir_noisy':'IR noise','both_noisy':'Both inputs noisy'}
def readgz(p):return json.loads(gzip.decompress(p.read_bytes()))
def iou(a,b):
 a=np.asarray(a);b=np.asarray(b);wh=np.maximum(0,np.minimum(a[2:],b[2:])-np.maximum(a[:2],b[:2]));inter=wh.prod()
 return inter/max(np.maximum(0,a[2:]-a[:2]).prod()+np.maximum(0,b[2:]-b[:2]).prod()-inter,1e-12)
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1]);args=ap.parse_args()
 root=args.root;src=root/'results/dark_ablation';dest=root/'docs/dark_ablation';dest.mkdir(parents=True,exist_ok=True)
 records=readgz(src/'predictions.json.gz');manifest=readgz(src/'cohort_manifest.json.gz');rows={x['id']:x for x in manifest['samples']};selected=manifest['gallery_ids'];ledger=[]
 for case in CASES:
  fig,axes=plt.subplots(2,4,figsize=(17,10))
  for i,cls in enumerate(['apple','banana']):
   ident=selected[cls];row=records[ident];gt=rows[ident]['annotation']['annotations']
   for j,(method,title) in enumerate(zip(METHODS,TITLES)):
    rel=Path('gallery')/cls/case/(method+'.png');path=src/rel;digest=hashlib.sha256(path.read_bytes()).hexdigest();assert digest==row['gallery_sha256'][rel.as_posix()]
    pixels=np.asarray(Image.open(path).convert('RGB'));assert list(pixels.shape[:2])==row['native_hw']
    record=row['cases'][case]['methods'][method];assert hashlib.sha256(np.ascontiguousarray(pixels).tobytes()).hexdigest()==record['detector_rgb8_sha256']
    ax=axes[i,j];ax.imshow(pixels,interpolation='nearest');ax.axis('off');target=j==0;boxes=gt if target else [b for b in record['predictions']['restricted'] if b['score']>=.25];errors=[]
    for b in boxes:
     x1,y1,x2,y2=b['bbox'];bad=not target and any(iou(b['bbox'],g['bbox'])>=.5 and b['class_id']!=g['class_id'] for g in gt)
     color='#32bd60' if target else '#ef5350' if bad else '#00b9ef';label=NAMES[b['class_id']]+(' GT' if target else f" {b['score']:.2f}")
     ax.add_patch(Rectangle((x1,y1),x2-x1,y2-y1,fill=False,edgecolor=color,linewidth=1.8));ax.text(x1,max(0,y1-2),label,color='white',fontsize=9,va='bottom',bbox={'facecolor':'black','alpha':.8,'pad':1,'edgecolor':'none'})
     if bad:errors.append(label)
    status='GT' if target else ('No detection >=0.25' if not boxes else 'Wrong class' if errors else 'Predicted boxes')
    ax.set_title(f"{cls.capitalize()} | {title}\n{status}",fontsize=12)
    ledger.append({'id':ident,'case':case,'method':method,'image':str(rel),'image_sha256':digest,'head_mode':'GT' if target else 'restricted','boxes':boxes})
  fig.suptitle('Dark-only apple/banana task | '+CASE_NAMES[case],fontsize=17)
  fig.subplots_adjust(top=.9,bottom=.07,hspace=.25,wspace=.04,left=.01,right=.99)
  fig.text(.5,.025,'Green: unchanged GT; cyan: fixed-detector predictions; red: wrong class. Orange excluded globally before NMS. Native pixels; no brightening.',ha='center',fontsize=10)
  for ext in ['png','pdf']:fig.savefig(dest/('retained_'+case+'.'+ext),dpi=180)
  plt.close(fig)
 (dest/'gallery_index.json').write_text(json.dumps({'selection':manifest['gallery_rule'],'selected_ids':selected,'head_mode':'fixed apple/banana output restriction','prediction_threshold':.25,'entries':ledger},indent=2)+'\n')
 print('DARK_GALLERY_RENDERED',len(ledger))
if __name__=='__main__':main()

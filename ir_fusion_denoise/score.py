"""CPU scoring for public validation, withheld camera blocks, and labeled full-v11 descriptions."""
from .io import *
import argparse
from . import metrics
from collections import defaultdict
metrics.CLASSES=CLASSES

def main():
 p=argparse.ArgumentParser();p.add_argument('--dataset',type=Path,default=ROOT/'data/v11');p.add_argument('--results',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--domain',choices=['own','public'],default='own');p.add_argument('--partition',choices=['evaluation','tune','train','all'],default='evaluation');p.add_argument('--split-manifest',type=Path,default=ROOT/'configs/camera_split.jsonl');a=p.parse_args();quality=defaultdict(list);pred=defaultdict(dict);sources={};ann={};splits={}
 if a.domain=='own':
  ann={x['id']:x for x in lines(a.dataset/'annotations.jsonl')};sources={x['id']:x for x in lines(a.dataset/'pairs.jsonl')};splits={x['id']:x for x in lines(a.split_manifest)};wanted={k for k in sources if a.partition=='all' or splits[k]['partition']==a.partition};source_rows=[(k,read(a.results/(k+'.json'))) for k in sorted(wanted)]
 else:
  source_rows=[(x['id'],x) for p in sorted(a.results.rglob('*.json')) if (x:=read(p)).get('results') is not None];wanted={k for k,_ in source_rows};assert len(wanted)==len(source_rows),'Duplicate public result ID';expected={x['id'] for x in lines(ROOT/'configs/public_validation_manifest.jsonl')};assert wanted==expected,('Incomplete public benchmark',len(wanted),len(expected))
  for k,q in source_rows:
   sources[k]=q
   if q['content']=='fruit':ann[k]={'annotations':q['annotations'],'ignore_regions':[],'condition':q['condition'],'evaluation_subset':'main'}
 for ident,q in source_rows:
  row=sources[ident];assert q['id']==ident;assert q['domain']==a.domain
  if a.domain=='own':assert q['partition']==splits[ident]['partition'];assert q['source_hashes']==row['image_hashes'] and q['reference_sha256']==row['reference_sha256']
  for result in q['results']:
   key=result['method'],result['noise_case']
   if ident in ann:pred[key][ident]=result.get('predictions',[])
   if result['quality'] and row['content']=='nonfruit':
    for group in ['nonfruit/all','nonfruit/'+row['condition']]:quality[group,*key].append(result['quality'])
 qs=[]
 for (group,method,case),vals in sorted(quality.items()):
  keys=['psnr','ssim','edge_error']+(['mse'] if 'mse' in vals[0] else []);qs.append({'group':group,'method':method,'noise_case':case,'images':len(vals),**{k:float(np.mean([v[k] for v in vals if v[k] is not None])) for k in keys}})
 jsonl(a.output/'quality_summary.jsonl',qs);ann={k:v for k,v in ann.items() if k in wanted};groups={'fruit_all':set(ann),'fruit_main':{k for k,x in ann.items() if x['evaluation_subset']=='main'},'reflection_diagnostic':{k for k,x in ann.items() if x['evaluation_subset']!='main'}}
 for condition in ['normal','poor_light','no_light']:groups['main/'+condition]={k for k in groups['fruit_main'] if ann[k]['condition']==condition}
 ds=[]
 for group,ids in groups.items():
  if not ids:continue
  gt={k:ann[k] for k in ids}
  for (method,case),predictions in sorted(pred.items()):ds.append({'group':group,'method':method,'noise_case':case,**metrics.detection(gt,predictions)})
 jsonl(a.output/'detection_summary.jsonl',ds);write(a.output/'scoring_complete.json',{'complete':True,'domain':a.domain,'partition':a.partition if a.domain=='own' else 'public_validation','pairs':len(source_rows),'fruit':len(ann),'nonfruit':sum(x['content']=='nonfruit' for k,x in sources.items() if k in wanted),'classes':CLASSES,'quality_rows':len(qs),'detection_rows':len(ds),'split_manifest_sha256':sha(a.split_manifest) if a.domain=='own' else None,'annotation_sha256':sha(a.dataset/'annotations.jsonl') if a.domain=='own' else None,'within_session_adaptation':a.domain=='own','includes_training_images':a.domain=='own' and a.partition=='all','image_quality_aggregation':'image-weighted within lighting/corruption cell','tracks':['fruit_detection','nonfruit_fusion_quality'],'combined_score':None});print('SCORING_COMPLETE',a.domain,a.partition,len(source_rows),flush=True)
if __name__=='__main__':main()

"""Compare every frozen aggregate metric, allowing only numerical roundoff."""
import argparse,json,math
from pathlib import Path

def rows(root,name):return {(x['group'],x['method'],x['noise_case']):x for x in map(json.loads,(root/name).read_text().splitlines())}
def compare(a,b,path,tol):
 if isinstance(a,dict):
  if not isinstance(b,dict) or a.keys()!=b.keys():raise AssertionError(path+' keys differ')
  for k in a:compare(a[k],b[k],path+'/'+str(k),tol)
 elif isinstance(a,list):
  if not isinstance(b,list) or len(a)!=len(b):raise AssertionError(path+' lengths differ')
  for i,(x,y) in enumerate(zip(a,b)):compare(x,y,path+'/'+str(i),tol)
 elif isinstance(a,(int,float)) and not isinstance(a,bool):
  if not isinstance(b,(int,float)) or not math.isclose(a,b,rel_tol=tol,abs_tol=tol):raise AssertionError(f'{path}: {a} != {b}')
 elif a!=b:raise AssertionError(f'{path}: values differ')
def main():
 ap=argparse.ArgumentParser();ap.add_argument('expected',type=Path);ap.add_argument('actual',type=Path);ap.add_argument('--tolerance',type=float,default=1e-10);a=ap.parse_args()
 for name in ['detection_summary.jsonl','quality_summary.jsonl']:
  x,y=rows(a.expected,name),rows(a.actual,name);compare(x,y,name,a.tolerance);print('MATCH',name,len(x))
if __name__=='__main__':main()

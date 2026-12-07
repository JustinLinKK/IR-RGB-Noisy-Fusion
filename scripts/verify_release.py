"""Verify distributed code, configuration and model/dataset payload hashes."""
import argparse,hashlib,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--skip-dataset-zips',action='store_true');a=ap.parse_args();rows=[json.loads(x) for x in (ROOT/'release_manifest.jsonl').read_text().splitlines()];checked=0
 for x in rows:
  if a.skip_dataset_zips and x['path'].startswith('datasets/') and x['path'].endswith('.zip'):continue
  p=ROOT/x['path']
  if not p.is_file() or p.stat().st_size!=x['bytes'] or sha(p)!=x['sha256']:raise RuntimeError('Missing or changed release file: '+x['path'])
  checked+=1
 model=json.loads((ROOT/'provenance/release.json').read_text());assert sha(ROOT/'assets/weights/proposed.pt')==model['checkpoint_sha256'];assert not list((ROOT/'assets/weights').glob('joint_*.pt'));print('RELEASE_VERIFIED',checked,'files; proposed checkpoint',model['checkpoint_sha256'])
if __name__=='__main__':main()

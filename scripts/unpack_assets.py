"""Verify and unpack Git LFS dataset shards. Standard library only."""
import argparse,hashlib,json,os,stat,zipfile
from pathlib import Path,PurePosixPath
ROOT=Path(__file__).resolve().parents[1]
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--groups',nargs='+',choices=['validation_v11','public_fusion','public_detector']);ap.add_argument('--verify-only',action='store_true');a=ap.parse_args()
 manifest=json.loads((ROOT/'datasets/archives.json').read_text());groups=set(a.groups or [x['group'] for x in manifest['archives']]);files={x['path']:x for x in map(json.loads,(ROOT/'datasets/files.jsonl').read_text().splitlines()) if x['group'] in groups}
 for row in manifest['archives']:
  if row['group'] not in groups:continue
  path=ROOT/'datasets'/row['path']
  if not path.exists() or path.stat().st_size!=row['bytes']:raise RuntimeError(f'Missing LFS payload: {path}. Run git lfs pull.')
  if sha(path)!=row['sha256']:raise RuntimeError(f'Archive hash mismatch: {path}')
  with zipfile.ZipFile(path) as z:
   for info in z.infolist():
    name=PurePosixPath(info.filename)
    if name.is_absolute() or '..' in name.parts or info.filename not in files or stat.S_ISLNK(info.external_attr>>16):raise ValueError('Unexpected archive member: '+info.filename)
    dest=ROOT.joinpath(*name.parts);rec=files[info.filename]
    if dest.exists() and dest.stat().st_size==rec['bytes'] and sha(dest)==rec['sha256']:continue
    if a.verify_only:raise RuntimeError('Missing or changed extracted file: '+str(dest))
    dest.parent.mkdir(parents=True,exist_ok=True);temp=dest.with_name(dest.name+'.extracting');h=hashlib.sha256()
    with z.open(info) as src,temp.open('wb') as target:
     for block in iter(lambda:src.read(8*1024*1024),b''):h.update(block);target.write(block)
    if h.hexdigest()!=rec['sha256']:temp.unlink();raise RuntimeError('Extracted hash mismatch: '+info.filename)
    os.replace(temp,dest)
  print('VERIFIED',path.name,flush=True)
 print('ASSETS_READY',len(files),flush=True)
if __name__=='__main__':main()

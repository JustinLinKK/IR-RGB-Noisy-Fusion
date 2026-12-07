"""Unpack the frozen per-pair predictions; no inference is performed."""
import hashlib,json,zipfile
from pathlib import Path,PurePosixPath
ROOT=Path(__file__).resolve().parents[1]
def main():
 m=json.loads((ROOT/'results/frozen_archive.json').read_text());p=ROOT/m['path'];h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 if h.hexdigest()!=m['sha256']:raise RuntimeError('Frozen-results archive mismatch. Run git lfs pull.')
 with zipfile.ZipFile(p) as z:
  if z.testzip() is not None:raise RuntimeError('Corrupt ZIP')
  for info in z.infolist():
   name=PurePosixPath(info.filename)
   if name.is_absolute() or '..' in name.parts or not any(info.filename.startswith(prefix) for prefix in ['results/frozen/own_results/','results/frozen/public_results/','results/frozen/ablation_own/','results/frozen/ablation_public/']):raise ValueError('Unexpected result path')
   dest=ROOT.joinpath(*name.parts);dest.parent.mkdir(parents=True,exist_ok=True);data=z.read(info);tmp=dest.with_suffix('.tmp');tmp.write_bytes(data);tmp.replace(dest)
 print('FROZEN_PREDICTIONS_READY',m['pairs'])
if __name__=='__main__':main()

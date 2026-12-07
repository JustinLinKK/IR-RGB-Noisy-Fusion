"""Build independently extractable, checksummed ZIP shards for Git LFS. CPU only."""
import argparse,hashlib,json,os,zipfile
from pathlib import Path

def sha(p):
 h=hashlib.sha256()
 with Path(p).open("rb") as f:
  for b in iter(lambda:f.read(8*1024*1024),b""):h.update(b)
 return h.hexdigest()
def main():
 ap=argparse.ArgumentParser();ap.add_argument("--repo",type=Path,required=True);ap.add_argument("--public-cache",type=Path,required=True);ap.add_argument("--detector-data",type=Path,required=True);a=ap.parse_args();out=a.repo/"datasets";out.mkdir(exist_ok=True)
 groups=[("validation_v11",a.repo/"data/v11","data/v11"),("public_fusion",a.public_cache,"data/public/fusion"),("public_detector",a.detector_data,"data/public/detector")];archives=[];allfiles=[]
 for group,source,prefix in groups:
  complete=out/(group+".json")
  if complete.exists():
   saved=json.loads(complete.read_text());assert all((out/x["path"]).stat().st_size==x["bytes"] and sha(out/x["path"])==x["sha256"] for x in saved["archives"]);archives+=saved["archives"];allfiles+=saved["files"];continue
  paths=sorted(x for x in source.rglob("*") if x.is_file() and "__pycache__" not in x.parts and x.suffix not in [".tmp",".cache"] and not (group=='validation_v11' and ('registration_maps' in x.parts or x.name=='retired_release_metadata.zip')))
  shards=[];items=[];size=0
  for path in paths:
   if items and size+path.stat().st_size>1_700_000_000:shards.append(items);items=[];size=0
   items.append(path);size+=path.stat().st_size
  if items:shards.append(items)
  records=[];files=[]
  for i,paths in enumerate(shards,1):
   name=f"{group}-{i:02d}-of-{len(shards):02d}.zip";dest=out/name;temp=dest.with_suffix(".partial");assert not dest.exists(),str(dest)
   with zipfile.ZipFile(temp,"w",compression=zipfile.ZIP_STORED,allowZip64=True) as z:
    for path in paths:
     rel=prefix+"/"+path.relative_to(source).as_posix();h=hashlib.sha256();info=zipfile.ZipInfo(rel,(2026,12,7,0,0,0));info.external_attr=0o100644<<16
     with path.open("rb") as inp,z.open(info,"w",force_zip64=True) as dst:
      for block in iter(lambda:inp.read(8*1024*1024),b""):h.update(block);dst.write(block)
     files.append({"group":group,"path":rel,"bytes":path.stat().st_size,"sha256":h.hexdigest()})
   with zipfile.ZipFile(temp) as z:assert z.testzip() is None
   temp.replace(dest);record={"group":group,"path":name,"bytes":dest.stat().st_size,"sha256":sha(dest),"files":len(paths),"zip_crc":"passed"};records.append(record);print(json.dumps(record),flush=True)
  complete.write_text(json.dumps({"archives":records,"files":files},indent=2)+"\n");archives+=records;allfiles+=files
 (out/"archives.json").write_text(json.dumps({"schema":1,"format":"independently extractable ZIP shards; Git LFS","archives":archives,"uncompressed_bytes":sum(x["bytes"] for x in allfiles),"files":len(allfiles)},indent=2)+"\n")
 (out/"files.jsonl").write_text("".join(json.dumps(x)+"\n" for x in allfiles));print("DATASET_ARCHIVES_COMPLETE",len(allfiles),flush=True)
if __name__=="__main__":main()

"""Build missing input archives without changing any split or source file."""
import csv,json,hashlib,os,zipfile,time,concurrent.futures
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];B=Path('/mnt/huawei_deepcad/benchmark');U=ROOT/'outputs/02_eval_runs/unified_paper';V=U/'validation';OUT=ROOT/'outputs/collaborator_handoff/FM_eval_data_supplement'
def dump(p,x):
 p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix(p.suffix+'.tmp');t.write_text(json.dumps(x,indent=2)+'\n');t.replace(p)
def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def arcname(p):
 if p.is_relative_to(B):return 'benchmark/'+str(p.relative_to(B))
 return str(p.relative_to(ROOT))
def build(name,files):
 dst=OUT/'archives'/name;record=OUT/'audit'/(name+'.json')
 if dst.exists() and record.exists():return json.loads(record.read_text())
 if dst.exists():raise RuntimeError('Uncertified output exists: '+str(dst))
 files=sorted(set(map(Path,files)));entries=[];partial=dst.with_suffix(dst.suffix+'.partial')
 print('PACK',name,len(files),sum(p.stat().st_size for p in files),flush=True)
 with zipfile.ZipFile(partial,'w',compression=zipfile.ZIP_STORED,allowZip64=True) as z:
  for p in files:
   before=p.stat();digest=hashlib.sha256()
   with p.open('rb') as src,z.open(arcname(p),'w',force_zip64=True) as target:
    while chunk:=src.read(4*1024*1024):digest.update(chunk);target.write(chunk)
   after=p.stat();assert (before.st_size,before.st_mtime_ns)==(after.st_size,after.st_mtime_ns),p
   entries.append(dict(path=arcname(p),bytes=before.st_size,sha256=digest.hexdigest()))
  z.writestr('PACKAGE_FILES.json',json.dumps(entries,indent=2))
 with zipfile.ZipFile(partial) as z:
  assert len(z.infolist())==len(entries)+1
  bad=z.testzip();assert bad is None,bad
 digest=sha(partial);partial.replace(dst)
 result=dict(archive=str(dst),bytes=dst.stat().st_size,gib=dst.stat().st_size/2**30,sha256=digest,members=len(entries),crc_test='PASS',source_files=entries)
 dump(record,result);print('COMPLETE',name,result['bytes'],flush=True);return result

def plans():
 jobs={}
 jobs['pcam_full.zip']=list((B/'Classification/PatchCamelyon/hf_parquet/data').glob('*.parquet'))
 jobs['nct_crc_he_full_classification.zip']=list((B/'Retrieval_Clustering/NCT-CRC-HE/1aurent_hf_parquet/data').glob('*.parquet'))
 proof=json.loads((V/'ai_native_nucls_qc_canonical.json').read_text());files=[B/x for x in proof['canonical_files']]
 files += list((B/'ood/ood_detection/datasets/NuCLS/raw/QC/QC/train_test_splits').glob('*'))
 jobs['nucls_corrected_qc.zip']=[p for p in files if p.is_file()]
 m=json.loads((ROOT/'outputs/02_eval_inputs/formal_v4/bbbc038_official_manifest.json').read_text());files=[]
 for split,records in m['splits'].items():
  for r in records:
   files.append(Path(r['instances']))
   if split!='train':files.append(Path(r['image']))
 files += [Path(x) for x in m['source_hashes'] if '/official_labels/' in x]
 jobs['bbbc038_official_supplement.zip']=files
 m=json.loads((ROOT/'outputs/02_eval_inputs/formal_v4/rsna_bone_age_manifest.json').read_text())
 jobs['rsna_bone_age_complete.zip']=[Path(r['path']) for r in m['records']]+[Path(x) for x in m['label_paths']]
 extra=OUT/'audit/extra_files.json'
 if extra.exists():jobs['current_input_supplement.zip']=[Path(x) for x in json.loads(extra.read_text())]
 for name,listing in [('nucls_qc_labels.zip','nucls_label_files.json'),('rsna_pneumonia_eval_tiff.zip','pneumonia_files.json')]:
  path=OUT/'audit'/listing
  if path.exists():jobs[name]=[Path(x) for x in json.loads(path.read_text())]
 return jobs
if __name__=='__main__':
 jobs=plans();dump(OUT/'audit/new_pack_plan.json',{n:[str(x) for x in files] for n,files in jobs.items()})
 with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
  results=list(pool.map(lambda item:build(*item),jobs.items()))
 dump(OUT/'audit/new_packages_complete.json',results)

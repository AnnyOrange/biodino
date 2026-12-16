"""Admit anchors and FM models to the official Spheroid patch protocol."""
import json,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'scripts'))
from run_unified_paper_spheroid import U,MANIFEST,PROTOCOL,dump,prepare
ANCHORS=['biodino_1tb_l','biodino_5tb_l','biodino_20tb_l']
def main():
 cfg=prepare();jobs=[]
 audit=json.loads((U/'spheroid_spatial_audit.json').read_text())
 archive=U/'audits/spheroid_official_split_20261031';archive.mkdir(parents=True,exist_ok=True)
 if not (archive/'spatial_audit_before.json').exists():dump(archive/'spatial_audit_before.json',audit)
 audit.update(status='OFFICIAL_PATCH_SPLIT_ACCEPTED_WITH_OVERLAP',reason='User accepted official patch split, 2026-10-31. Preserve overlap evidence; no spheroid-independent claim.',execution_protocol=PROTOCOL)
 dump(U/'spheroid_spatial_audit.json',audit)
 config=json.loads((U/'config.json').read_text())
 models=ANCHORS+[m['model'] for m in config['models'] if m['kind']=='fm']
 for task in config['tasks']:
  if task['dataset']=='spheroid_lsfm':task.update(protocol=PROTOCOL,implementation_status='Shared frozen slice/3D head implemented; real fits pending; official patch overlap accepted',sample_manifest=str(MANIFEST),metric='f1',domain='ID',data_complete=True)
 dump(U/'config.json',config)
 for model in models:
  key=model+'__spheroid_official__bundled0to4'
  jobs.append(dict(key=key,claim_key=key,model=model,task='centroid_detection_3d',dataset='spheroid_lsfm',fold='fixed',seed='bundled0to4',entrypoint='run_unified_paper_spheroid.py',args=['--model',model],requires=[str(MANIFEST)],min_free_mib=8000,expected_peak_mib=8192,host_peak_mib=16384,allowed_hosts=['3090-qi','5090-zxr'] if model in ANCHORS else ['5090-zxr'],result=str(U/'results'/model/'spheroid_lsfm/component_result.json'),log=str(U/'logs'/f'{key}.log')))
 dump(U/'spheroid_queue.json',dict(tasks=jobs,protocol=PROTOCOL))
 path=U/'five_scale_full_id_queue.json';q=json.loads(path.read_text());known={j['key'] for j in q['tasks']}
 q['tasks']=[j for j in jobs if j['model'] in ANCHORS and j['key'] not in known]+q['tasks'];dump(path,q)
 dump(archive/'admission.json',dict(time=time.time(),models=models,protocol=PROTOCOL,head_seeds=5,total_fits=5*len(models),queue=str(U/'spheroid_queue.json'),note='Admission is not completion. Author split retained; project frozen-head recipe recorded before test.'))
 print('Admitted',models)
if __name__=='__main__':main()

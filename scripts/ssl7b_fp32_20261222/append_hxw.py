from pathlib import Path
import hashlib,json,shutil
q=Path('ssl7b_fp32_20261222')
p=Path('hd/dinov3/outputs/02_eval_runs/unified_paper/config.json')
campaign=Path('campaign_fp32/jobs.json')
read=lambda f:json.loads(f.read_text())
def update(path,before,value):
 if value==before:return
 b=path.with_name(path.name+'.before_ssl7b_20261222')
 if not b.exists():shutil.copy2(path,b)
 tmp=path.with_name(path.name+'.staging_ssl7b')
 tmp.write_text(json.dumps(value,indent=2)+'\n')
 assert read(path)==before
 tmp.replace(path)
models=read(q/'models.json')
conf=read(p);known={x['model']:x for x in conf['models']}
for m in models:
 s=m['step']
 assert any(l.startswith(m['checkpoint_sha256']+' ') and f'weights/{s}/' in l for l in (q/'hxw.sha').read_text().splitlines())
 assert hashlib.sha256(Path(Path(m['train_config']).name).read_bytes()).hexdigest()==m['train_config_sha256']
 if m['model'] in known:assert m==known[m['model']],(known[m['model']],m)
 known[m['model']]=m
before=read(campaign)
a={j['key']:j for j in before['jobs']}
for j in read(q/'jobs.json')['jobs']:
 assert all('/VERIFIED' in r or 'selected_recipe.json' in r or 'lc25000' in r for r in j['requires'])
 if j['key'] in a:assert a[j['key']]==j
 else:assert not any(k['result']==j['result'] for k in a.values())
 a[j['key']]=j
sorted([tuple(j['sort'])+(j['key'],) for j in a.values() if j.get('sort')])
update(p,conf,dict(conf,models=list(known.values())))
update(campaign,before,dict(before,jobs=list(a.values())))
print('queue',len(before['jobs']),len(a))

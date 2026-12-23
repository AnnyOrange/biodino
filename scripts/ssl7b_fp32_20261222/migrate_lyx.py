import json, pathlib, shutil
R=pathlib.Path('/mnt/huawei_deepcad/dinov3');Q=R/'outputs/02_eval_runs/ssl7b_fp32_20261222'
base=json.load(open(Q/'lyx/jobs.json'))
zxr=json.load(open(Q/'zxr/main/jobs.json'))['jobs']
# Only move checkpoints already resident on lyx. Do not make the 4-7 cards wait for a 54GB transfer.
chosen=[]
for j in zxr:
    if j['step'] not in (16383,8191): continue
    if j['key'] in {x['key'] for x in base['jobs']}: continue
    j=json.loads(json.dumps(j))
    j['allowed_hosts']=['5090-lyx-xr']
    j['requires']=[str(Q/'lyx'/f'verified_{j["step"]}') if x.endswith('/VERIFIED') or x.endswith(f'/verified_{j["step"]}') else x for x in j['requires']]
    chosen.append(j)
assert chosen, 'no migration jobs'
assert len({j['key'] for j in chosen})==len(chosen)
# No user result can be overwritten.
assert not {j['result'] for j in chosen} & {j['result'] for j in base['jobs']}
json.dump({'jobs':base['jobs']+chosen},open(Q/'lyx/jobs_migrated.json','w'),indent=1)
# The scheduler reads jobs.json. Preserve the old file and write a complete staged list.
(Q/'lyx/jobs.before_migrate_20261222.json').write_text((Q/'lyx/jobs.json').read_text())
(Q/'lyx/jobs.json').write_text((Q/'lyx/jobs_migrated.json').read_text())
# Merge the two resident models into lyx's config. Keep the existing no-AMP model unchanged.
old=json.load(open(Q/'lyx/paper/config.json')); new=json.load(open(Q/'zxr/paper/config.json'))
by={m['model']:m for m in old['models']}
for m in new['models']:
    if m['step'] in (16383,8191): by[m['model']]=m
old['models']=list(by.values())
(Q/'lyx/paper/config.json').write_text(json.dumps(old,indent=1)+'\n')
# Copy the two models' segmentation invocation manifests and merge inventory cells.
oldi=json.load(open(Q/'lyx/paper/biodino_segmentation_inventory.json'))
newi=json.load(open(Q/'zxr/paper/biodino_segmentation_inventory.json'))
keys={(x['model'],x['dataset'],x['split']) for x in oldi['cells']}
for x in newi['cells']:
    if x['model'].endswith(('ck16383_evalfp32','ck8191_evalfp32')) and (x['model'],x['dataset'],x['split']) not in keys:
        oldi['cells'].append(x);keys.add((x['model'],x['dataset'],x['split']))
(Q/'lyx/paper/biodino_segmentation_inventory.json').write_text(json.dumps(oldi,indent=1)+'\n')
# Record only paths that must be copied to lyx.
paths=[]
for step in (16383,8191):
    for f in (Q/'zxr/paper').glob(f'**/*ck{step}_evalfp32/**/*'):
        if f.is_file(): paths.append(str(f.relative_to(Q/'zxr/paper')))
print('chosen',len(chosen),'by_family',__import__('collections').Counter(j['family'] for j in chosen),'by_step',__import__('collections').Counter(j['step'] for j in chosen),'files',len(paths))
(Q/'lyx/migrate_paths.txt').write_text('\n'.join(paths)+'\n')

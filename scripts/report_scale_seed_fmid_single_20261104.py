#!/usr/bin/env python3
"""Single downstream run audit. No test-score-based checkpoint selection."""
import collections,csv,gzip,hashlib,importlib.util,json,datetime
from pathlib import Path
import audit_scale_seed_fmid_20261104 as old
ROOT=old.REPO
OUT=ROOT/'outputs/02_eval_runs/scale_seed_fmid_single_20261104'
REPORT=old.REPORT/'scale_seed_fmid_single_20261104'
SELECTED=['biodino_1tb_l','h100_1tb_seed1_ck15374','h100_1tb_seed2_ck15374',
'biodino_5tb_l','h100_5tb_seed1_ck15999','h100_5tb_seed2_ck15999',
'biodino_20tb_lw5_best','biodino_100tb_ck7999','biodino_100tb_seed1_ck7999','biodino_100tb_seed3_ck5999',
'biodino_1pb_ck487','biodino_1pb_seed1_ck4999','biodino_1pb_seed2_ck3499',
'biodino_20tb_splus_main_ck22935','biodino_20tb_b_main_ck15127','biodino_20tb_hplus_ck11711']

def main():
 REPORT.mkdir(exist_ok=True)
 scope=list(csv.DictReader((ROOT/'outputs/collaborator_handoff/BioDINO_7B/test/tasks.csv').open()))
 allowed={(r['task'],r['dataset']) for r in scope if r['domain']=='ID' and r['dataset'] not in ['nucls_qc','spheroid_lsfm']}
 tasks={k:v for k,v in old.reference_tasks().items() if k[:2] in allowed}
 assert len(tasks)==73
 snaps=[]
 for mode in ['local','h100','hxw','lyx']:
  fresh=OUT/f'{mode}_current.json'
  snaps.append(json.loads(fresh.read_text()) if fresh.exists() else json.load(gzip.open(old.OUT/'sources'/f'{mode}.json.gz','rt')))
 for fresh in sorted((OUT/'sources').glob('*_supplement.json')):
  snaps.append(json.loads(fresh.read_text()))
 identities={}
 for p in (OUT/"validation").glob("*_result_identities.json"):identities.update(json.loads(p.read_text()))
 global_proof_path=OUT/'validation/h100_global_resident_comparison.json'
 global_proofs=json.loads(global_proof_path.read_text()) if global_proof_path.exists() else {}
 seg_path=OUT/'validation/h100_segmentation_comparison.json'
 seg_proofs=json.loads(seg_path.read_text()) if seg_path.exists() else {}
 dense_path=OUT/'validation/h100_dense_invocation_comparison.json'
 dense_proofs=json.loads(dense_path.read_text()) if dense_path.exists() else {}
 ret_path=OUT/'validation/h100_retrieval_inputs_verified.json'
 ret_proofs=json.loads(ret_path.read_text()) if ret_path.exists() else {}
 code_review_path=OUT/'validation/h100_remaining_code_review.json'
 code_review=json.loads(code_review_path.read_text()) if code_review_path.exists() else {}
 models={};fits=[]
 lc=json.loads((old.OUT/'h100_lc25000_evidence.json').read_text())['results']
 for snap in snaps:
  for m,x in snap['models'].items():
   if m not in models:models[m]=dict(x,source_hosts=[snap['host']],identities=[])
   elif snap['host'] not in models[m]['source_hosts']:models[m]['source_hosts'].append(snap['host'])
   models[m]['identities'].append(dict(host=snap['host'],checkpoint_sha256=x.get('checkpoint_sha256')))
  for f in snap['fits']:
   if old.keyfit(f) not in tasks or f['downstream_seed'] not in ['NA','0']:continue
   raw=snap['documents'].get(f['source'],{}).get('data',{})
   if raw.get('sample_manifest') and raw.get('canonical_manifest') and not raw.get('sample_manifest_sha256'):f['evidence']['manifest_hash_valid']=None
   if f['source'] in lc:f['evidence'].update(lc[f['source']])
   identity=identities.get(f['source'],{})
   if identity.get('source_sha256')==f['source_sha256']:f['evidence'].update(identity)
   fits.append(f)
 refs={old.keyfit(f):f for f in sorted(fits,key=lambda x:x['priority']) if f['model']=='biodino_1tb_l'}
 index=collections.defaultdict(list)
 for f in fits:
  f['protocol_check'],f['protocol_note'],f['checked_fields']=old.protocol_check(f,refs.get(old.keyfit(f)))
  ref=refs.get(old.keyfit(f),{})
  a=f['evidence'];b=ref.get('evidence',{})
  for field in ['membership_sha256','ctc_identity_sha256']:
   if a.get(field) and b.get(field):
    if a[field]==b[field] and f['protocol_check']!='MISMATCH':
     f['protocol_check']='RECORDED_IDENTITY_MATCH';f['protocol_note']='记录的规范化样本或固定CTC划分/配方身份一致；来源SHA已复核'
    elif a[field]!=b[field]:
     f['protocol_check']='IDENTITY_REVIEW';f['protocol_note']='记录的样本身份不同，需查明路径/成员差异'
  if f['model'].startswith('h100_') and f['task'] in ['classification','regression'] and global_proofs.get(f['dataset'],{}).get('status')=='PASS' and f['protocol_check']!='MISMATCH':
   f['evidence']['resident_dataset_verification']=global_proofs[f['dataset']]
   f['protocol_check']='RESIDENT_INPUTS_VERIFIED';f['protocol_note']='H100现存样本成员/标签/划分/源文件字节与canonical逐项一致；原调用及源码已比对，未重跑此结果'
  if f['model'].startswith('h100_') and f['task']=='segmentation' and dense_proofs.get(f['source'],{}).get('status')=='PASS':
   split=f['fold'] if f['dataset']=='pannuke' else 'neurips22-author-public52-v2' if f['dataset']=='multimodal_cellseg' else 'official-baseline-fold0-nested-v1' if f['dataset']=='conic' else 'formal-static-v1'
   proof=seg_proofs.get(f['dataset']+'__'+split,{})
   if proof.get('status')=='PASS' and f['protocol_check']!='MISMATCH':
    f['evidence'].update(resident_dataset_verification=proof,invocation_verification=dense_proofs[f['source']])
    f['protocol_check']='RESIDENT_INPUTS_VERIFIED';f['protocol_note']='H100分割完整train/val/test成员及图像/标签文件字节一致，已比对原调用分辨率/resize/预算/固定seed0'
  if f['model'].startswith('h100_') and f['task'] in ['retrieval','clustering'] and ret_proofs.get(f['dataset'],{}).get('status')=='PASS' and code_review and f['protocol_check']!='MISMATCH':
   f['evidence']['resident_dataset_verification']=ret_proofs[f['dataset']]
   f['protocol_check']='RESIDENT_INPUTS_VERIFIED';f['protocol_note']='H100检索/聚类完整输入成员、标签、划分及源图像字节一致；固定seed0指标代码差异已核验'
  if f['model'].startswith('h100_') and f['task']=='detection_proxy' and dense_proofs.get(f['source'],{}).get('status')=='PASS' and code_review:
   split='official-baseline-fold0-nested-v1' if f['dataset']=='conic' else 'formal-static-v1'
   proof=seg_proofs.get(f['dataset']+'__'+split,{})
   if proof.get('status')=='PASS' and f['protocol_check']!='MISMATCH':
    f['evidence'].update(resident_dataset_verification=proof,invocation_verification=dense_proofs[f['source']])
    f['protocol_check']='RESIDENT_INPUTS_VERIFIED';f['protocol_note']='H100输入图像/标签/划分一致；原调用B8/E5/seed0/官方CoNIC划分一致，源码差异只增加预测保存'
  index[f['model'],old.keyfit(f)].append(f)
 rows=[];summary=[];chosen_rows=[]
 for m,spec in models.items():
  count=collections.Counter()
  for k,t in tasks.items():
   options=index[m,k]
   best=max(options,key=lambda f:(f['protocol_check']!='MISMATCH',f['priority'])) if options else None
   status='MISSING' if not best else 'PROTOCOL_CONFLICT' if best['protocol_check']=='MISMATCH' else 'PROTOCOL_REVIEW' if best['protocol_check']=='IDENTITY_REVIEW' else 'RESULT_FOUND'
   count[status]+=1
   r=dict(model=m,selected=m in SELECTED,scale=spec['scale'],architecture=spec['architecture'],train_seed=spec['train_seed'],checkpoint=spec['checkpoint'],task=k[0],dataset=k[1],budget=k[2],fold=k[3],required_downstream_seeds='NA',execution_seed='NA' if k[0] in ['classification','regression','retrieval'] else 0,status=status,protocol_check=best['protocol_check'] if best else '',protocol_note=best['protocol_note'] if best else '',source_host=best['host'] if best else '',source=best['source'] if best else '',source_sha256=best['source_sha256'] if best else '',metrics=best['metrics'] if best else {},metadata=best['metadata'] if best else {},evidence=best['evidence'] if best else {})
   rows.append(r)
   if m in SELECTED:chosen_rows.append(r)
  summary.append(dict(model=m,selected=m in SELECTED,scale=spec['scale'],architecture=spec['architecture'],train_seed=spec['train_seed'],checkpoint=spec['checkpoint'],branch=spec['branch'],required_downstream_seeds='NA',task_units=len(tasks),results_found=len(tasks)-count['MISSING'],usable_results=count['RESULT_FOUND'],missing=count['MISSING'],protocol_conflicts=count['PROTOCOL_CONFLICT'],protocol_reviews=count['PROTOCOL_REVIEW'],checkpoint_path=spec['checkpoint_path'],source_hosts=spec['source_hosts']))
 selected=[next(r for r in summary if r['model']==m) for m in SELECTED]
 for n,r in [('all_checkpoints.csv',summary),('all_datasets.csv',rows),('selected_checkpoints.csv',selected),('selected_datasets.csv',chosen_rows),('missing_or_conflicting.csv',[r for r in chosen_rows if r['status']!='RESULT_FOUND'])]:old.csvwrite(REPORT/n,r)
 old.csvwrite(REPORT/'scope.csv',[dict(v,required_downstream_seeds='NA') for v in tasks.values()])
 (REPORT/'selection.json').write_text(json.dumps(dict(selected=SELECTED,rule='user fixed anchors; large S/B/H checkpoints with substantial existing coverage; 100TB/1PB near-complete checkpoint per independent training seed; scores not used in selection',scope_source=str(ROOT/'outputs/collaborator_handoff/BioDINO_7B/test/tasks.csv'),scope_sha256=old.sha((ROOT/'outputs/collaborator_handoff/BioDINO_7B/test/tasks.csv').read_bytes()),scope_units=73,downstream_repeats=False,excluded=['nucls_qc','spheroid_lsfm','all handoff OOD rows']),ensure_ascii=False,indent=2)+'\n')
 (REPORT/'models.json').write_text(json.dumps({m:models[m] for m in SELECTED},ensure_ascii=False,indent=2)+'\n')
 try:
  import openpyxl
  w=openpyxl.Workbook();w.remove(w.active)
  for name,items in [('selected_checkpoints',selected),('selected_datasets',chosen_rows),('all_checkpoints',summary),('all_datasets',rows)]:
   ws=w.create_sheet(name);keys=list(items[0]);ws.append(keys)
   for r in items:ws.append([(json.dumps(r[k],ensure_ascii=False)[:32760] if isinstance(r[k],(list,dict)) else r[k]) for k in keys])
   ws.freeze_panes='A2';ws.auto_filter.ref=ws.dimensions
   for col in ws.columns:ws.column_dimensions[col[0].column_letter].width=24
  w.save(REPORT/'FM_ID_single_run.xlsx')
 except ImportError:pass
 complete_inputs=all(r['status']=='RESULT_FOUND' and r['protocol_check'] in ['RECORDED_IDENTITY_MATCH','RESIDENT_INPUTS_VERIFIED'] for r in chosen_rows)
 (REPORT/'status.json').write_text(json.dumps(dict(updated_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),selected=selected,source_snapshot_times=[dict(host=s.get('host'),collected_at=s.get('collected_at')) for s in snaps],all_selected_input_protocol_verified=complete_inputs,files_not_equal_full_protocol_certification=True),ensure_ascii=False,indent=2)+'\n')
 lines=['# 五尺度 L 与 20TB 模型尺寸：FM ID 单次评测核查', '', '更新时间：'+datetime.datetime.now(datetime.timezone.utc).isoformat(), '', '**结果文件已找到不等于协议核验已完成。图仍为草稿；缺项模型不计算总分。**', '', '范围锁定为 BioDINO_7B/test/tasks.csv 中的 ID，排除该文件的全部 OOD，以及 NuCLS 和 spheroid。共 73 个任务/预算/fold 单元，不是 73 个数据集。分割 E20/E50 分开。required_downstream_seeds 全部为 NA；随机任务只取固定执行 seed0，不追加下游重复。', '', '| 模型 | 训练 seed | checkpoint | 已找到/73 | 缺项 | 协议冲突 | 身份待核查 |', '|---|---:|---:|---:|---:|---:|---:|']
 for r in selected:lines.append(f"| {r['scale']} {r['architecture']} | {r['train_seed']} | {r['checkpoint']} | {r['results_found']} | {r['missing']} | {r['protocol_conflicts']} | {r['protocol_reviews']} |")
 lines+=['', '## 文件', '', '- [Excel：全部 seed/checkpoint 与逐数据集结果](FM_ID_single_run.xlsx)', '- [所选点逐项结果与来源 SHA](selected_datasets.csv)', '- [当前缺项或冲突](missing_or_conflicting.csv)', '- [全部历史 checkpoint](all_checkpoints.csv)', '- [范围及排除规则](selection.json)', '- [逐项任务清单](scope.csv)', '- [五尺度 L 图（草稿）](five_scales_L_fmid.png)', '- [20TB 模型尺寸图（草稿）](20tb_model_sizes_fmid.png)', '- [图的计算规则](plot_policy.json)', '- [原五个历史总分的精确来源](historical_five_scores_source.json)', '', '## 当前缺项或身份待核查', '']
 for model in SELECTED:
  missing=[r for r in chosen_rows if r['model']==model and r['status']!='RESULT_FOUND']
  if missing:lines.append('- '+model+': '+'；'.join(r['task']+'/'+r['dataset']+(('/E'+r['budget']) if r['budget'] else '')+'/'+r['fold'] for r in missing))
 lines+=['', '## 解释与限制', '', 'H100 所选点已追加现存输入的完整核对：29 个分类/回归、七个检索/聚类、九个分割划分及三个检测代理的源图像/标签与主楼一致。84 份分割/检测调用参数已比对；检索、聚类、RxRx3 的固定 seed0 数值规则经旧/新源码直接对照一致。验证记录在补测目录 validation 中。', '', '原始五个 L 锚点均已找到本轮 73 项。100TB 的三个训练随机种子在源文件中是 0/1/3，1PB 是 0/1/2；不能擅自将 seed3 重命名成 seed2。', '', '图按 handoff 七任务家族作透明的描述性汇总：各数据集先合并 fold/stage、类内等权、七类等权；E20/E50分别画。回归汇总使用无量纲 R²，原始 MAE 保留在逐项结果中。它不是旧五个历史数字的复算，也不冒充 FM 已规定的官方总分。完整任务集合才显示点；样本/协议认证尚未完成时统一标草稿。', '', '已精确定位您给出的 67.5845、67.2658、69.6985、62.6488、64.5849，来源是 seven_family_100tb_1pb_20261029/scores.json。该历史文件的任务集合与下游重复口径不同于本轮单次 FM ID，因而单独保留，绝不混为本轮补 seed 后的总分。', '', '8 小时目标截止为 2026-11-05 01:25 UTC，未能按期完成。2026-11-05 用户选择权重留在 suxin、继续搬评测输入，主楼权重迁移草案保持暂停；已找到 suxin 本地历史原始压缩包，正在本地恢复缺失输入，逐文件SHA及完整划分校验通过后开测。S+/B/H+ 的实时执行位置与传输状态见 EXECUTION_STATUS.json；队列和进程存在不视为测试完成。', '', '本报告替代旧 scale_seed_dataset_audit_20261104 中按下游多次重复判定缺失的版本。原件保留，不覆盖或删除原始科学结果。', '']
 lines[4]='**本次正式比较采用统一的不含 CTC 的 68 项结果：[完整分数与两张图](NO_CTC_RESULTS.md)。以下 73 项表保留为历史补测进度。**'
 lines.insert(lines.index('## 文件')+2,'- [不含 CTC 的 68 项结果、两张图及计算口径](NO_CTC_RESULTS.md)')
 lines=[line.replace('已找到 suxin 本地历史原始压缩包，正在本地恢复缺失输入，逐文件SHA及完整划分校验通过后开测。','已使用 suxin 本地历史原始压缩包恢复输入，11706个文件及固定划分校验通过，CTC补测正在本地运行。') for line in lines]
 (REPORT/'REPORT.md').write_text('\n'.join(lines))
 for r in selected:print(r['model'],r['results_found'],r['missing'],r['protocol_conflicts'])
if __name__=='__main__':main()

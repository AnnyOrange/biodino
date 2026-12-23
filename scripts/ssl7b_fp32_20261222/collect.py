"""Read the isolated runs. Never update the original selection or select a seed."""
import json, csv, statistics, time, datetime
from pathlib import Path
import details,os
os.umask(0o022)
from openpyxl import Workbook
from openpyxl.styles import Font,PatternFill
from openpyxl.utils import get_column_letter
R=Path(__file__).resolve().parents[2]
O=R/'outputs/02_eval_runs'; Q=O/'ssl7b_fp32_20261222'
def read(p):return json.loads(p.read_text())
def save(p,txt):
 t=p.with_suffix('.tmp');t.write_text(txt);t.replace(p)
def base(i):return f'biodino_7b_ld094_ssl_ld094_ck{i}'
ds=['crc-val-he-7k','nct-crc-he-1k']
book=Workbook();book.remove(book.active)
def sheet(title,rows,filename):
 p=Q/filename
 t=p.with_suffix('.tmp')
 with t.open('w',encoding='utf-8-sig',newline='') as f:csv.writer(f).writerows(rows)
 t.replace(p)
 s=book.create_sheet(title);s.freeze_panes='C2'
 for ix,row in enumerate(rows):
  s.append(row)
  for c in s[s.max_row]:
   if ix==0:
    c.fill=PatternFill('solid',fgColor='16445F');c.font=Font(color='FFFFFF',bold=True)
   elif ix%2==1:c.fill=PatternFill('solid',fgColor='E8F4F3')
   if isinstance(c.value,float):c.number_format='0.0000'
 for i,col in enumerate(zip(*rows),1):s.column_dimensions[get_column_letter(i)].width=max(13,min(65,4+max(len(str(c).encode('gbk','ignore')) for c in col)))
 s.auto_filter.ref=s.dimensions
now=datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%d %H:%M UTC')
counts=[['主机','任务数','完成','在跑','失败','待跑','状态时间 UTC']]
jobs=[['主机','ck','类别','数据集','状态','GPU','任务名','本地文件']]
for h in ['zxr','lyx','hxw']:
 statuses=[Q/h/'status.json']
 if h=='zxr':statuses.append(Q/h/'main/status.json')
 sts=[read(v) for v in statuses if v.exists()]
 running={k:x for a in sts for k,x in a['running'].items()}
 failed={k for a in sts for k in a['failed_exhausted']}
 seen=[]
 for j in read(Q/h/('full.json' if h=='zxr' else 'jobs.json'))['jobs']:
  k=j['key'];p=Q/h/'paper'/j['result'].split('/unified_paper/')[1]
  state='完成' if p.is_file() else '在跑' if k in running else '失败' if k in failed else '待跑'
  seen.append(state)
  jobs.append([h,j['step'],j['family'],j['dataset'],state,running.get(k,{}).get('gpu',''),k,str(p)])
 counts.append([h,len(seen),*[seen.count(k) for k in ('完成','在跑','失败','待跑')],time.strftime('%m-%d %H:%M:%S',time.gmtime(max(a['time'] for a in sts))) if sts else '未同步'])
total=['合计',*[sum(x[i] for x in counts[1:]) for i in range(1,6)],now];counts.append(total)
results=[['ck','数据集','权重和前向','Recall@1 (%)','NMI 五次均值','NMI 标准差',*[f'NMI seed{i}' for i in range(5)],'样本数','类别数','特征 SHA256','结果目录']]
for step,h,old in [(16383,'zxr',O/'7b_ld094_qi_workspace_20261130/paper/results'),(20479,'lyx',Q/'historical')]:
 for d in ds:
  manifest=None
  for suffix,kind in [('', 'BF16 权重 + BF16 AMP'),('_evalfp32','FP32 权重 + BF16 AMP'),('_evalfp32_noamp','FP32 权重 + FP32 前向')]:
   p=(Q/h/'paper/results' if suffix else old)/(base(step)+suffix)/'retrieval_clustering'/d
   if not (p/'component_result.json').exists():continue
   r=read(p/'retrieval_result.json')
   if manifest is None:manifest=r['manifest_sha256']
   assert manifest==r['manifest_sha256']
   vals=[]
   for i in range(5):
    v=read(p/f'seed{i}/clustering_result.json')
    assert v['seed']==i and v['feature_sha256']==r['feature_sha256'] and v['manifest_sha256']==manifest
    vals.append(100*v['metrics']['nmi'])
   results.append([step,d,kind,r['metrics']['recall_at_1']*100,statistics.mean(vals),statistics.stdev(vals),*vals,r['n_samples'],r['n_classes'],r['feature_sha256'],str(p)])
fmfile=R/'plot/fig3/fig3_csv_20261210/additional/fm26_7b_per_dataset_long.csv'
models=['cytoself','chief','musk','deepcellmorpho','uni','virchow','gigapath','hoptimus0','genbio_pathfm','gpfm','dinov3_official_7b_fp8off_ck0']
fm=[['FM11','7K R@1','7K NMI 均值','1K R@1','1K NMI 均值','前向','权重加载方式','源表 seed 口径']]
rows=list(csv.DictReader(fmfile.open(encoding='utf-8-sig')))
for m in models:
 a=[next(r for r in rows if r['model']==m and r['dataset']==d and r['metric']==metric) for d in ds for metric in ('recall_at_1','nmi')]
 fm.append([m,*[float(r['value']) for r in a],'BF16 autocast','冻结骨干转 BF16' if m==models[-1] else '沿用加载器默认精度，无统一 BF16 转换',a[-1]['downstream_seeds']])
sheet('精度对照',results,'precision.csv')
sheet('FM11',fm,'fm11.csv')
sheet('seed1 各类分簇',details.matrix(results),'confusion.csv')
sheet('主任务分数',details.summary(jobs),'scores.csv')
sheet('任务进度',counts,'progress.csv')
sheet('任务明细',jobs,'jobs.csv')
sheet('说明',[['项目','口径'],['更新时间',now],['检索','留一检索 Recall@1 × 100。'],['聚类','MiniBatchKMeans，NMI × 100，固定 seed 0 至 4，列出样本标准差。'],['精度','FP32 前向对照禁用 AMP 和 TF32。三种设置均沿用 FP16 特征存储，再转 FP32 聚类。'],['可比性','历史与重测可能跨 GPU 和运行环境。两项新设置在同机比较。'],['分簇表','簇编号只在同一行配置内有意义，不同模型或 seed 的簇编号不能直接比较。'],['主任务分数','只列有结果的指标。缓存步骤、纯前向对照不计入。详见任务明细。'],['源权重','六份原始 checkpoint 的存储均为 FloatStorage，旧精度由加载器转换。'],['FM11 来源',str(fmfile)],['完整性','缺少五个 seed 的组合不进精度对照。主任务按原 73 项模板，含缓存步骤。'],['基准','旧版筛选表使用 seed 1。此版本独立保存，未改原表。']],'notes.csv')
p=Q/'precision.xlsx';t=Q/'precision.tmp.xlsx';book.save(t);t.replace(p)
def table(rows):
 def line(row):return '| '+' | '.join(f'{v:.4f}' if isinstance(v,float) else str(v) for v in row)+' |'
 return '\n'.join([line(rows[0]),line(['---']*len(rows[0])),*[line(r) for r in rows[1:]]])
save(Q/'STATUS.md',f'# 7B 纯 SSL 补测　{now}\n\n'+table(counts)+'\n\n按结果文件统计。438 项主任务含缓存，另有 4 项关闭 AMP 的前向对照。\n\n## 检索和聚类\n\n'+table([r[:11] for r in results])+'\n\n## FM11\n\n'+table([r[:5] for r in fm])+'\n')
save(Q/'progress.json',json.dumps(dict(time=now,counts=counts,failed=[r[6] for r in jobs if r[4]=='失败']),ensure_ascii=False,indent=2))
print(total,flush=True)
if total[2]==total[1]:save(Q/'COMPLETE',now)

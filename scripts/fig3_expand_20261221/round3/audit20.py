"""Audit the two historical shortlists from the repository root. No inference."""
from pathlib import Path
from collections import Counter
import json, zipfile, re, hashlib, subprocess
import numpy as np
import pandas as pd
from openpyxl import Workbook,load_workbook
from openpyxl.styles import Font, PatternFill, Alignment
from openpyxl.utils import get_column_letter
o=Path('plot/fig3/expansion_20261221')
t=o/'protocol_audit_20261222'
x=Path('outputs/02_eval_runs/fig3_expand_20261221')
z=x/'round3'
u=o/'round3/pretrain_audit'
inv=Path('outputs/00_reports/hs0_hs6_1tb_5tb_fm14_20260924/sft_curation_inventory_20261113')
hist=pd.read_csv(t/'review_input_20.csv')
current=pd.read_csv(o/'round3/fig3_screened_19.csv')
pd.testing.assert_frame_equal(hist[hist.dataset.ne('qpi')].reset_index(drop=True),current)
assert len(hist)==hist.dataset.nunique()==20
native="""pollen23|Pollen23|花粉物种分类|23 类同物种检索|改任务|按图分层 5 折|发布页作者为 test，未确认原始版本或独立玻片，790 张去重后 788 张|14950305
herlev|Herlev|宫颈细胞分类、核分割|7 类同标签检索|改任务|按图分层 5 折|Herlev 衍生发布包，未做患者或玻片隔离|20149084
bbbc050|BBBC050|小鼠胚胎三维时序细胞核分割|最大投影回归三维实例数|改任务|121 训练、44 测试|训练 11 个胚胎，测试 4 个，QCANet 非零实例 ID 数作目标|B
bbbc002|BBBC002|果蝇 Kc167 细胞计数，按样本汇总偏差|两位标注者均值，逐图计数回归|同目标|留一处理组，5 折|原评价聚合每个样本 10 个视野，当前对逐图预测算 R²，仅 5 组|B
bbbc015|BBBC015|U2OS 囊泡反应与剂量响应测定|12 个剂量合成 3 档分类|改任务|留一重复行，3 折|同孔 4 个视野不跨折，类别与板列位置相关|B
bbbc003|BBBC003|胚胎细胞计数、前景识别|二值前景分割|同目标|文件名前 7 位分 3 折|15 张图，按前缀分组，未核实生物学独立性|B
qpi|QPI|定量相位显微图细胞分割|PC3 与 PNT1A 前景分割|同目标|留一细胞系，2 折|标注与无标注分包。去重后 242 和 205 张。整个系列保留给 Fig. 4|4771831
bbbc009|BBBC009|红细胞 DIC 轮廓及像素一致率或转换 AUC|填充轮廓后前景分割|同目标|6 h、48 h 交替留出|合计 5 张图、2 个组|B
pollen12|Pollen12|花粉物种分类及重叠花粉分割|12 类物种分类|同目标|按图分层 5 折|发布页 390 张，包中实际 392 张。Prosopis glandulosa 为 52 张，发布表为 50 张|20149533
bbbc026|BBBC026|肝细胞和成纤维细胞共培养分割、定量|仅板列 01 和 23 二分类|改任务|按板行分组 4 折|标签由板列决定，多个模型满分|B
spheroid|Spheroid LSFM|三维细胞核中心点检测|SH-SY5Y 最大投影回归中心点数|改任务|30 训练、18 测试|旧 Fig. 4 曾收录。训练和测试共用 2 个球体，全部测试块与训练块有体素交叠|14138806
idr0017|IDR0017|药物和遗传背景相互作用表型筛选|10 个细胞系标签分类|改任务|按图分层 5 折|未核验板、孔和视野隔离|I
bbbc025|BBBC025|RNAi Cell Painting 形态谱及种子效应|6 类可见结构检索|改任务|按图分层 5 折|通道或结构标签检索，不能据此推断扰动检索性能|B
bbbc051|BBBC051|肾皮质细胞类型分类|6 类细胞类型分类|同目标|按图分层 5 折|原库按 3 份组织分组，未按组织留出|B
idr0037|IDR0037|HipSci 人 iPSC 系的表型变异研究|8 个细胞系标签分类|改任务|按图分层 5 折|未按实验板或视野留出。训练抽样和评测共享 7 个细胞系标签|I
bbbc017|BBBC017|HT29 shRNA 有丝分裂调控因子筛选|15 个靶标弱标签分类|改任务|按图分层 5 折|包含对照标签，未按板或孔留出|B
fmd|FMD|荧光显微图像去噪|BPAE 同通道跨显微镜检索|改任务|留一显微镜类型，3 折|使用 avg50 图，未沿用去噪论文的第 19 视野测试方案|https://openaccess.thecvf.com/content_CVPR_2019/papers/Zhang_A_Poisson-Gaussian_Denoising_Dataset_With_Real_Fluorescence_Microscopy_Images_CVPR_2019_paper.pdf
biosr|BioSR|低分辨率与高分辨率配对的超分辨率重建|仅高分辨率图，3 类结构检索|改任务|按图分层 5 折|只取 CCPs、F-actin、Microtubules 的 SIM_gt|https://figshare.com/articles/dataset/BioSR/13264793
idr0072|IDR0072|蛋白质亚细胞定位参考库|10 个定位或标记标签检索|改任务|按图分层 5 折|未核验同细胞或视野隔离|I
dhm|DHM|正常与地中海贫血红细胞数字全息图|正常与地贫二分类|同目标|按图分层 5 折|各抽取 250 张后去重，未隔离供者|https://www.nature.com/articles/s41597-023-02818-4"""
def link(k,src):
 if src=='B':return 'https://bbbc.broadinstitute.org/'+k.upper()
 if src=='I':return 'https://idr.openmicroscopy.org/study/'+k+'/'
 return 'https://zenodo.org/records/'+src if src.isdigit() else src
desc={a[0]:a[1:] for a in (l.split('|') for l in native.splitlines())}
assert list(desc)==list(hist.dataset)
study=pd.read_csv(z/'raw/studies.csv')
study['image_id']=study.idx+'|'+study.filename
sph=json.loads(Path('outputs/02_eval_runs/unified_paper/spheroid_spatial_audit.json').read_text())
pairs=pd.DataFrame(sph['overlap_pairs'])
assert pairs.test.nunique()==18 and len(pairs)==74 and pairs.identical_overlap_pixels.all()
pairs.to_csv(t/'spheroid_pairs.csv',index=False)
ids={}; out=[]; split=[]; cy=[]
for r in hist.itertuples():
 k=r.dataset
 with np.load(x/f'round{r.round}/data/{k}.npz') as d:
  a,f,cv=d['ids'],d['fold'],int(d['cv'])
  assert len(set(a))==len(a)
  ids[k]=set(a)
  if not cv:
   if k=='bbbc050':
    with zipfile.ZipFile(x/'round2/raw/BBBC050_Images.zip') as arc:
     origin={i:int(i.split('/')[1]=='test') for i in arc.namelist() if i.endswith('.tif') and i.startswith('Images/')}
   else:
    assert k=='spheroid'
    origin={}
    for m in sph['records']:
     p=Path(m['image'])
     assert hashlib.sha256(p.read_bytes()).hexdigest()==m['sha256']
     origin[m['split']+'/'+m['sample']+'/'+p.stem]=int(m['split']=='test')
   assert dict(zip(a,f))==origin
  assert (len(a) if cv else sum(f==1))==r.N
  part=pd.DataFrame({'dataset':k,'image_id':a,'fold':f})
  part['usage']='CV' if cv else np.where(f==1,'test','train')
  sub=study[study.dir_name.eq(k) & (r.round==3)]
  if len(sub):
   part=part.merge(sub[['image_id','dset','label']],on='image_id',how='left',validate='one_to_one')
   assert part.dset.notna().all() and part.groupby('fold').dset.nunique().eq(2).all()
   for j,v in part.groupby('fold'):
    cy.append([k,j,sum(v.dset=='train'),sum(v.dset=='val')])
  split.append(part)
  if k=='pollen12':assert sum('prosopis glandulosa' in i.lower() for i in a)==52
  if k=='idr0037':hips=part
  name,reference,task,rel,how,note,src=desc[k]
  out.append([name,reference,task,rel,'原目录' if not cv else '自划',how,' / '.join(map(str,np.bincount(f))),r.metric,r.N,'CytoImageNet' if len(sub) else '发布包',note,link(k,src)])
cy=pd.DataFrame(cy,columns=['数据集','当前折号','原 train','原 val'])
assert len(cy)==30
cy.to_csv(t/'cyto_splits.csv',index=False)
pd.concat(split).to_csv(t/'sample_splits.csv',index=False)
plates=pd.read_csv(z/'raw/idr0037-screenA-plates.tsv',sep='\t',header=None,index_col=0)[1]
ann=pd.read_csv(z/'raw/idr0037-screenA-annotation.csv')
assert ann.Plate.map(plates).notna().all()
key=ann['Characteristics [Cell Line]'].str.lower()
h=pd.crosstab(key,ann.Plate.map(plates).str.contains('idr0034')).loc[sorted(hips.label.unique())]
h.columns=['其他板孔数','IDR0034 板孔数']
h['评测图数']=hips.label.value_counts()
assert (h.iloc[:,1]>0).sum()==1 and h.iloc[:,2].sum()==480
# Search sampled source fields and aliases. This cannot certify absence.
pattern='pollen|polen23|anadenanthera|herlev|cervical.cell|smear|tokuoka|qcanet|bbbc[-_]?0(02|03|09|15|26|50|51|25|17)|pnt1a|qpi|spheroid|sh-sy5y|cytoimagenet|cpg0018|singh.seedseq|woloshuk|thalass|digital.hologra|/dhm|idr00(17|34|37|72)|/2-FMD/|/17-BioSR/'
assert len(list((inv/'raw_meta').glob('*/*.jsonl')))==220
hits=subprocess.check_output(['rg','-ij2','--no-filename','-g','*.jsonl',pattern,str(inv/'raw_meta')],text=True)
markers={'idr0017':'idr0017','idr0037':'idr0034','idr0072':'idr0072','biosr':'/17-BioSR/','fmd':'/2-FMD/'}
counts=Counter()
acq={Path(path).parents[1].name:plate for plate,path in plates.items()}
assert len(acq)==len(plates)
cells=ann.set_index(['Plate','Plate Row','Plate Column'])['Characteristics [Cell Line]'].str.lower()
hip_hits=[]
drug=pd.read_csv(z/'raw/idr0017-screenA-annotation.csv',usecols=['Image Directory Name','Characteristics [Cell Line]']).drop_duplicates().set_index('Image Directory Name')['Characteristics [Cell Line]'].str.lower()
assert drug.index.is_unique
drugs=Counter()
ref=Counter()
matched=[]
for line in hits.splitlines():
 d=json.loads(line)
 p=d.get('source_path',d.get('original_path',''))
 k,=[k for k,m in markers.items() if m in p]
 counts[k]+=1
 if k=='idr0017':drugs[drug[Path(p).parent.name]]+=1
 if k=='idr0072':ref['MCF10A' if 'mcf10a' in p.lower() else 'NMuMG' if 'nmumg' in p.lower() else '未标明']+=1
 if k=='idr0037':
  f=Path(p)
  plate=acq[f.parents[1].name]
  row,col=map(int,re.match(r'r(\d+)c(\d+)',f.name).groups())
  hip_hits.append((plate,row,col,cells.get((plate,row,col)),str(f),d['_key']))
 if k=='fmd':
  v=p.split('/')
  image=f'Generation/FMD/extracted/{v[-4]}/gt/{v[-2]}/avg50.png'
 elif k=='biosr':
  v=Path(p).name.split('#')
  image='_'.join(v[1:3])
 else:continue
 if image in ids[k]:matched.append([k,image,Path(p).name,d['_shard'],d['_key']])
hip_hits=pd.DataFrame(hip_hits,columns=['plate','row','col','label','source','member'])
hip_hits.to_csv(t/'hipsci_matches.csv',index=False)
h['抽样记录数']=hip_hits.label.value_counts().reindex(h.index,fill_value=0)
assert len(hip_hits)==929 and hip_hits.plate.nunique()==48 and (h['抽样记录数']>0).sum()==7 and h['抽样记录数'].sum()==217
h=h[['评测图数','抽样记录数']]
h.to_csv(t/'hipsci.csv')
lab=pd.concat(split)
a17=lab[lab.dataset.eq('idr0017')].label.value_counts()
f17=pd.DataFrame({'评测数':a17,'训练抽样记录':pd.Series(drugs)}).fillna(0).astype(int)
assert len(a17)==10 and f17.loc[a17.index,'训练抽样记录'].sum()==2600 and (f17.loc[a17.index,'训练抽样记录']>0).all()
f17.to_csv(t/'idr0017.csv')
a72=study[study.image_id.isin(ids['idr0072'])].cell_type.fillna('未标明').replace({'mcf 10a':'MCF10A','nmumg':'NMuMG'}).value_counts()
assert ref=={'MCF10A':47,'NMuMG':55,'未标明':73} and a72.sum()==471
pd.DataFrame({'评测数':a72,'训练抽样路径':pd.Series(ref)}).to_csv(t/'idr0072.csv')
fields=pd.DataFrame(matched,columns=['dataset','eval_id','source_file','shard','key']).sort_values(['dataset','eval_id','key'])
fields.to_csv(t/'field_ids.csv',index=False)
ns=fields.groupby('dataset').eval_id.nunique().to_dict()
print(counts,ns)
evidence=pd.read_csv(u/'source_audit.csv').set_index('dataset')
assert all(counts[k]==evidence.loc[k,'sampled_records'] for k in markers)
pix=pd.read_csv(u/'pixel_matches.csv')
for v in pix.itertuples():
 assert v.eval_id in ids[v.dataset] and v.mismatches==0 and v.eval_id in set(fields.eval_id)
facts={'fmd':f"至少 1 张整图像素匹配。{ns['fmd']}/180 个显微镜、通道及视野组合在抽样路径出现",
'biosr':f"至少 1 张图的中央裁块匹配。{ns['biosr']}/160 个结构及 Cell 编号在抽样路径出现",
'idr0017':'按官方采集目录映射，3,526 条中 2,600 条来自本次 10 个细胞系，10 类均出现，未确认同图',
'idr0072':'175 条中路径含 MCF10A 的 47 条、NMuMG 的 55 条，评测中分别有 332、100 张。未确认同图',
'idr0037':'训练池的 IDR0034 路径有 929 条抽样记录，217 条关联到 7 个评测细胞系，未确认同图'}
result=pd.DataFrame(out,columns=['数据集','发布任务或研究用途','实际评测','任务关系','划分','当前拆分','各折图数或训练 / 测试','指标','评测数','输入来源','注意事项','发布来源'])
result.insert(1,'处理',['Fig. 4 留用' if k=='qpi' else '空间重叠暂缓' if k=='spheroid' else '来源风险暂缓' if k in markers else '待复核' for k in hist.dataset])
result.insert(2,'预训练证据',[evidence.loc[k,'source_status'] if k in markers else '抽样未命中' for k in hist.dataset])
result.loc[hist.dataset.eq('idr0037'),'预训练证据']='同细胞系 7/8'
result.loc[hist.dataset.eq('idr0017'),'预训练证据']='同细胞系 10/10'
result['来源核验']=[facts.get(k,'抽样无明确命中，完整重叠率未知') for k in hist.dataset]
result['抽样匹配记录数']=[counts[k] for k in hist.dataset]
for c,key in [('自训 ck24575','ck24575'),('FM11 最强','top'),('差值','gap'),('排名','rank')]:
 result[c]=hist[key].round(4)
assert (result['划分']=='原目录').sum()==2
review=result[result['处理']=='待复核']
assert len(review)==13
result.to_csv(t/'audit20.csv',index=False,encoding='utf-8-sig')
review.to_csv(t/'review13.csv',index=False,encoding='utf-8-sig')
notes=[
 ['审查对象','两轮按表现筛选的 20 项，共用自训 BioPano 7B ld094 E4880 ck24575。没有合作方 ck26383 在这批任务上的结果。'],
 ['范围','QPI 全系列留给 Fig. 4。历史 20 项去掉 QPI 后为 19 项，另暂缓 5 项预训练风险和 1 项空间重叠，余 13 项待复核。'],
 ['协议','2 项沿用原目录但更改任务。18 项自行划分。未发现同时符合原任务和原划分的项目。未找到固定划分不表示违反发布要求。'],
 ['同目标','标签与原用途相符，可能修改数据子集、指标和评测单位。改任务表示重新定义了预测目标或评测任务。'],
 ['统计','BA 为平衡准确率，mAP 为类别等权平均精度，Dice 按图平均，R² 按留出预测计算。分数乘 100。此次为事后筛选。'],
 ['抽样','训练池共 5,531 个分片，抽查 220 个、880,977 条记录。1TB 池抽样的 189,912 条缺 dataset_name。抽样未命中不能证明独立。'],
 ['证据','FMD 和 BioSR 各确认 1 个查询图像素匹配。视野或 Cell 编号相同可涉及不同帧。元数据记录数包含重复裁块。'],
 ['边界','入池不能证明该步读取。无逐图消费记录，未见下游真值直接监督。未全面核查初始化、教师及 FM11 的预训练来源。'],
 ['交叉验证','每个折号轮流用作测试或查询。CytoImageNet 的 6 项都混用了原 train 和 val。折号从 0 起。'],
 ['IDR0037','按采集目录全名和行列匹配 IDR0037 发布表。训练池 IDR0034 的 929 条记录涉及 48 块板，217 条命中 7 个评测细胞系。'],
 ['Spheroid','旧 Fig. 4 涉及此来源，后移入 ID。原三维图块有 74 对训练测试交叠，涉及全部 18 个测试块。'],
 ['CytoImageNet','https://www.kaggle.com/datasets/stanleyhua/cytoimagenet'],
 ['IDR0034','https://idr.openmicroscopy.org/study/idr0034/'],
 ['实验板','https://github.com/IDR/idr0037-vigilante-hipsci/blob/2fa65c5bf6a752f1d76c019282ec6e9dc201e30b/screenA/idr0037-screenA-plates.tsv'],
 ['孔注释','https://github.com/IDR/idr0037-vigilante-hipsci/blob/2fa65c5bf6a752f1d76c019282ec6e9dc201e30b/screenA/idr0037-screenA-annotation.csv'],
 ['IDR0017 采集目录','https://github.com/IDR/idr0017-breinig-drugscreen/blob/c4d21db7639899c73d1aedfba08b3f4ce71f88b1/screenA/idr0017-screenA-annotation.csv']]
book=Workbook()
book.remove(book.active)
def sheet(name,df,widths):
 w=book.create_sheet(name)
 w.freeze_panes='B2'
 w.sheet_view.showGridLines=False
 w.append(list(df))
 for row in df.itertuples(index=False,name=None):w.append(row)
 for j,n in enumerate(widths,1):w.column_dimensions[get_column_letter(j)].width=n
 for i,row in enumerate(w.rows,1):
  w.row_dimensions[i].height=30 if i==1 else (60 if name!='原始分组' else 23)
  for j,c in enumerate(row):
   color='163653' if i==1 else ('F0F6FA' if i%2==0 else 'FFFFFF')
   if j==1:color={'Fig. 4 留用':'D8D6F0','来源风险暂缓':'FFE5C8','空间重叠暂缓':'FFCFC6','待复核':'D0ECE9'}.get(c.value,color)
   url=str(c.value).startswith('https://')
   if url:c.hyperlink=c.value;c.value='打开来源'
   c.fill=PatternFill('solid',fgColor=color)
   c.font=Font(name='Arial',size=10,bold=i==1 or j==0,color='FFFFFF' if i==1 else '0457A3' if url else '163653',underline='single' if url else None)
   c.alignment=Alignment(wrap_text=True,vertical='center',horizontal='left' if widths[j]>20 else 'center')
 w.auto_filter.ref=w.dimensions
width=[18,17,21,32,30,12,12,24,22,10,11,17,44,14,44,16,14,14,12,9]
sheet('审查说明',pd.DataFrame(notes,columns=['项目','结论与限制']),[23,100])
sheet('全部20项',result,width)
sheet('待复核13项',review,width)
sheet('原始分组',cy,[19,17,17,17])
sheet('HipSci来源',h.rename_axis('Cell line').reset_index(),[33,20,22])
book.save(t/'audit20.xlsx')
w=load_workbook(t/'audit20.xlsx')
assert [i.max_row for i in w.worksheets[1:]]==[21,14,31,9]
assert all(c.hyperlink for c in w.worksheets[1]['N'][1:])
w.close()
lines=['# Fig. 3 新增任务复核 · 2026-12-22','', '[工作簿](audit20.xlsx) · [20 项审查表](audit20.csv) · [13 项待复核](review13.csv) · [19 项原始分数](../round3/fig3_screened_19.csv)','']
lines.extend('- **'+n[0]+'**　'+n[1] for n in notes[:11])
lines+=['','## 逐项对照','','| 数据集 | 发布任务或研究用途 | 此次评测 | 任务关系 | 划分 | 预训练 | 处置 |','|---|---|---|---|---|---|---|']
for row in result.values:
 lines.append(f'| [{row[0]}]({row[13]}) | {row[3]} | {row[4]}（{row[9]}） | {row[5]} | {row[6]}，{row[7]} | {row[2]} | {row[1]} |')
lines+=['','## 核对材料','','[逐例划分](sample_splits.csv) · [CytoImageNet 逐折来源](cyto_splits.csv) · [HipSci 逐标签核对](hipsci.csv) · [Spheroid 空间重合](spheroid_pairs.csv)','',
'[预训练原始记录](../round3/pretrain_audit/README.md) · [视野和 Cell 编号匹配](field_ids.csv) · [确认像素匹配](../round3/pretrain_audit/pixel_matches.csv)','',
'FMD '+facts['fmd']+'。BioSR '+facts['biosr']+'。以上组合数不等于同图数。','',
'[IDR0017 细胞系](idr0017.csv) '+facts['idr0017']+'。[IDR0072 目录标记](idr0072.csv) '+facts['idr0072']+'。','',
'[HipSci 板孔映射](hipsci_matches.csv) 按训练图完整采集目录名匹配 IDR0037 的 plate，再按行列号关联细胞系。只看 IDR0034 路径前缀会漏掉更名的板。','',
' · '.join(f'[{k}]({v})' for k,v in notes[11:]),'',
'[Fig. 4 QPI](../../../fig4/qpi/README.md) · [历史 Fig. 4 清单](../../../fig4/panel_configuration.json) · [后续范围记录](../../../../outputs/00_reports/hs0_hs6_1tb_5tb_fm14_20260924/OOD_SCOPE.md)','',
'历史输入保存在 [review_input_20.csv](review_input_20.csv)。复核脚本为 scripts/fig3_expand_20261221/round3/audit20.py。']
(t/'README.md').write_text('\n'.join(lines)+'\n')

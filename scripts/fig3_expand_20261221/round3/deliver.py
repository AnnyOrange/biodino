"""Validate every result against its fixed input and produce the selection workbook."""
import hashlib,json
import numpy as np,pandas as pd
from pathlib import Path
from openpyxl import Workbook,load_workbook
from openpyxl.styles import Font,PatternFill,Alignment
from openpyxl.utils import get_column_letter
X=Path("outputs/02_eval_runs/fig3_expand_20261221/round3")
O=Path("plot/fig3/expansion_20261221/round3")
df=pd.read_csv(O/"all.csv")
fm=Path("plot/fig3/retrieval_candidates_20261221/fm11.txt").read_text().split()[:-1]+['official']
models=fm+['ck22527','ck24575']
assert len(df)==df.dataset.nunique()==len(list((X/'data').glob('*.npz')))==20
assert len(fm)==11 and df.n_fm.eq(11).all() and df.decision.ne('pending').all()
assert np.isfinite(df[models+['sd','ref_sd','lo','hi','gap']]).all().all() and df.valid.gt(0).all()
assert np.allclose(df[fm].max(axis=1),df.top)
assert np.allclose(df.ck24575-df.top,df.gap)
assert (((df[fm].sub(df.ck24575,axis=0)>1e-8).sum(axis=1)+1)==df['rank']).all()
manifest={}
for row in df.itertuples():
 name=row.dataset+'.npz';path=X/'data'/name
 sha=hashlib.sha256(path.read_bytes()).hexdigest()
 manifest[name]=sha
 with np.load(path) as a:
  fold,g,ids,y,cv=[a[k] for k in ['fold','groups','ids','y','cv']]
  tests=[]
  for i in (range(int(cv)) if cv else [1]):
   ii=fold==i
   assert ii.any() and not set(g[ii])&set(g[~ii])
   if row.task=='ret':assert set(y[ii])<=set(y[~ii])
   tests.extend(np.flatnonzero(ii))
  assert len(tests)==row.N and len(set(g[tests]))==row.groups
  for m in models:
   with np.load(X/'results'/m/name) as d:
    assert str(d['sha'])==sha and str(d['model'])==m and str(d['kind'])==row.task
    assert np.isfinite(d['pred']).all() and np.isclose(d['score'],getattr(row,m))
    assert all(np.array_equal(d[k],v[tests]) for k,v in [('ids',ids),('g',g),('fold',fold)])
    if row.task!='seg':assert np.array_equal(d['target'],y[tests])
(X/'verified_inputs.json').write_text(json.dumps(manifest,indent=2))
notes={
 'spheroid':'SH-SY5Y 计数，仅 18 个测试图块和 2 个组',
 'idr0017':'10 个细胞系标签，按图随机分折，未隔离板次',
 'bbbc025':'6 种结构标签，存在通道与类别混杂',
 'bbbc051':'肾皮质细胞类型，未隔离组织样本',
 'idr0037':'8 种细胞系标签，明场和荧光混合',
 'bbbc017':'15 类弱标签，差值区间跨零',
 'fmd':'3 类荧光通道，按显微镜类型留出，接近上限',
 'biosr':'3 类结构，图像级拆分，接近上限',
 'idr0072':'10 种结构标签，注意通道与类别混杂',
 'dhm':'与官方 7B 并列，未按供者分组，接近上限',
 'idr0080':'3 个细胞系标签，按图随机分折',
 'kag_leukemia':'两类弱标签，未按患者划分',
 'bbbc022':'16 类子集，按标签字母顺序选取',
 'idr0009':'4 类弱标签，按图随机分折',
 'bccd':'原 trainval 与 test，红细胞计数',
 'idr0093':'3 类结构，类频不均',
 'lifewatch':'95 类，每类 8 个图库样本和 4 个查询',
 'bbbc029':'20 dB 合成图像，仅保留至少 5 张的形状',
 'lungisbi':'测试图像 10 张，3 个组，R² 重抽极不稳定',
 'bbbc001':'6 张图，按图留一，计数取两位标注者平均值'}
cn={'first':'单独第一','tie':'并列第一','near':'接近第一','archive':'归档'}
tasks={'seg':'分割','cls':'分类','reg':'回归','ret':'检索'}
show={'spheroid':'Spheroid LSFM','biosr':'BioSR','kag_leukemia':'Leukemia','lifewatch':'LifeWatch','lungisbi':'Lung ISBI'}
audit=pd.read_csv(O/'pretrain_audit/source_audit.csv').set_index('dataset')
df['note']=df.dataset.map(audit.source_status)+' · '+df.dataset.map(notes).fillna('')
df['best_models']=df.apply(lambda r:', '.join(k for k in fm if abs(r[k]-r.top)<=1e-8),axis=1)
df['priority']=((df.ck24575>=100-1.e-8)&(df.top>=100-1.e-8)).astype(int)
df['selection']=df.decision.map(cn)
df['family']=df.task.map(tasks)
df['name']=df.dataset.map(lambda x:show.get(x,x.upper()))
kept=df[df.decision!='archive'].sort_values(['priority','gap','N'],ascending=[True,False,False])
assert len(kept)>=10
df['list']=np.where(df.dataset.isin(kept.dataset.head(10)),'候选 10',np.where(df.decision=='archive','归档','备选'))
cols=['name','family','metric','selection','rank','ck24575','sd','best_models','top','gap','lo','hi','ck22527','N','groups','valid','note']
heads=['数据集','任务','指标','结论','排名','ck24575','SD','最高对照（含并列）','对照分数','差值','差值下限','差值上限','ck22527','测试数','组数','有效重抽','备注']
widths=[16,10,10,15,9,13,11,43,12,12,12,12,13,11,9,11,53]
book=Workbook();book.remove(book.active)
def tab(label,data,cols,heads,widths):
 ws=book.create_sheet(label);ws.freeze_panes='C2';ws.sheet_view.showGridLines=False
 ws.append(heads)
 for row in data[cols].itertuples(index=False,name=None):ws.append(list(row))
 ws.auto_filter.ref=ws.dimensions
 for j,w in enumerate(widths,1):ws.column_dimensions[get_column_letter(j)].width=w
 for i,cells in enumerate(ws.rows,1):
  ws.row_dimensions[i].height=30
  for j,c in enumerate(cells):
   bg='193854' if i==1 else ('EFF5FA' if i%2==0 else 'FFFFFF')
   if i>1 and cols[j] in ['selection','gap','ck24575']:
    bg={'first':'C3ECE6','near':'FFECC5','tie':'DEDFFA','archive':'EBEDF0'}[data.iloc[i-2].decision]
   c.fill=PatternFill('solid',fgColor=bg)
   c.font=Font(name='Arial',size=10,bold=i==1 or j==0 or cols[j]=='ck24575',color='FFFFFF' if i==1 else '173654')
   c.alignment=Alignment(vertical='center',horizontal='left' if j==0 or cols[j] in ['note','best_models'] else 'center',wrap_text=True)
   if i>1 and cols[j] in models+['sd','top','gap','lo','hi']:c.number_format='0.00' if cols[j] not in ['gap','lo','hi'] else '+0.000;-0.000;0.000'
tab('候选 10',kept.head(10),cols,heads,widths)
tab('全部结果',df,['list']+cols,['去向']+heads,[13]+widths)
tab('逐模型分数',df,['name','metric']+models,['数据集','指标']+models,[16,10]+[max(len(k)+4,12) for k in models])
sheet=book.create_sheet('口径')
sheet.column_dimensions['A'].width=24;sheet.column_dimensions['B'].width=105
for a,b in [('探索性筛选','固定自训 E4880 ck24575，对比 11 个外部模型。与原图合作方 ck26383 分开。'),('来源','CytoImageNet 的子集按独立原始研究计数，使用弱标签，详见 README。无法排除预训练重叠。'),('对照','official 为 DINOv3-7B。ck22527 仅供核对。所有分数乘 100，差值由未舍入分数相减。'),('接近第一','排名前 3，落后不超过 1 分，配对差值的 95% 区间包含 0。该条件无法证明等效。'),('候选 10','按差值排序，多模型满分项排在最后，同分时测试数较多者在前。所有备选及归档均列在全部结果。'),('统计','配对分组 bootstrap 2,000 次，固定图库、训练集与对照身份。区间为百分位数，未校正事后筛选。'),('分组','组数很小时区间很不稳定。Lung ISBI 的大 SD 来自部分重抽样本中极小的目标方差。'),('适用范围','此表记录本次筛查结果。正式投稿前需独立数据验证、核查来源重叠和复核模型身份。')]:
 sheet.append([a,b]);sheet.row_dimensions[sheet.max_row].height=35
 for c in sheet[sheet.max_row]:
  c.alignment=Alignment(vertical='center',wrap_text=True);c.font=Font(name='Arial',size=11,bold=c.column==1,color='183451')
  c.fill=PatternFill('solid',fgColor='DCEFF3' if c.column==1 else 'F3F6FB')
p=O/'screening.xlsx'
book.save(p);check=load_workbook(p,read_only=True);assert check.worksheets[0].max_row==11 and check.worksheets[1].max_row==21;check.close()
pd.read_csv(O/'all.csv').set_index('dataset').loc[kept.dataset.head(10)].reset_index().to_csv(O/'shortlist10.csv',index=False)
print('verified',len(df)*len(models),'results',df.decision.value_counts().to_dict())
print(kept[['name','gap','rank']].to_string(index=False))

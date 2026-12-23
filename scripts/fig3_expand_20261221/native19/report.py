from score import *
import zipfile,openpyxl,shutil
from openpyxl.styles import Font,Alignment,PatternFill
from openpyxl.utils import get_column_letter
from openpyxl.utils.cell import coordinate_from_string
from openpyxl.worksheet.dimensions import ColumnDimension
src=o.parent/'protocol_audit_20261222'
r=pd.read_csv(src/'audit20.csv')
r=r[r['数据集']!='QPI'].copy()
d={
'BBBC050':'发布包按胚胎划分，11 个训练、4 个测试，121 + 44 个三维图像。采用 QCANet 实例标签。',
'Spheroid LSFM':'SH-SY5Y 训练 30 块，测试 18 块。两个球体同时出现在两组，全部测试块与训练块有体素交叠。',
'FMD':'作者加载器指定第 19 视野测试，其他 19 个用于训练。12 种条件、5 档噪声。另报 test_mix。',
'BioSR':'DL-SR 默认 6–35 训练、1–5 验证、36–50 测试。按编号复现，随机裁块由本次生成，五种结构等权。',
'Pollen23':'下载包为 790 个平铺 JPG，未找到官方样本分配表。尚未证实与 POLEN23E 原版逐图对应。',
'Pollen12':'论文报告交叉验证，未找到逐图折号。发布包中有 392 张原图，文献为 390 张。',
'Herlev':'原工作使用交叉验证。现有衍生发布包内有 917 对图像和掩膜，未找到可映射到原样本的固定折表。',
'DHM':'原论文按正常与地贫分目录，未找到固定训练和测试成员表。',
'BBBC002':'按处理样本汇总 10 个视野的计数偏差，未找到指定监督训练和测试的样本表。',
'BBBC003':'有计数和前景标注，未找到对这 15 张图的正式训练和测试分配。',
'BBBC009':'发布轮廓和像素级评价方法，未找到对这 5 张图的训练和测试分配。',
'BBBC015':'按板做剂量响应实验，未发现三档分类标签或相应的训练和测试划分。',
'BBBC026':'原用途为共培养分割和定量测定。未找到官方监督评估拆分，按板列分类不对应原任务。',
'BBBC017':'原任务是 shRNA 筛选。现有 CytoImageNet 的靶标类别不能恢复原研究的完整筛选设计及测试名单。',
'BBBC025':'原任务为 RNAi 形态谱及种子效应分析。未找到原研究的固定测试名单，通道标签不足以重建原任务。',
'BBBC051':'原论文重复随机拆分。NephNet 另有折分脚本，缺可对应的 HDF5 顺序和原始折表。TissueMNIST 是另行处理的数据集。',
'IDR0017':'原研究是化学遗传互作筛选。未找到可还原的正式测试样本表，细胞系标签不代表互作结果。',
'IDR0037':'原研究是 iPSC 表型差异分析。未找到原研究的固定测试成员表，细胞系子集不能恢复实验设计。',
'IDR0072':'原工作研究定位与信号强度等因素，未找到可映射的完整实验分组和固定测试清单。原筛查仅按标记标签检索。'}
assert len(r)==19 and set(r['数据集'])==set(d)
links=dict(zip(r['数据集'],r['发布来源']))
refs=pd.read_csv(o/'references.csv').set_index('file').url.to_dict()
links.update({'Herlev':'https://orbit.dtu.dk/en/publications/pap-smear-benchmark-data-for-pattern-classification/','BBBC051':'https://doi.org/10.1002/cyto.a.24274','Pollen12':'https://doi.org/10.1155/2016/5689346','BBBC050':refs['evaluation_seg.py'],'Spheroid LSFM':refs['SH-SY5Y.py'],'FMD':refs['data_loader.py'],'BioSR':refs['DataAugumentation_ForTest.m']})
risk=dict(zip(r['数据集'],r['预训练证据']))
risk.update({'FMD':'训练组 18 号视野确认同图。抽查未发现第 19 视野，混合包单列。','BioSR':'75 个测试细胞中 17 个确认原始帧入池，其中 14 帧参与本次输入平均。','IDR0017':'旧筛查的 10/10 细胞系名称出现，未确认同图。','IDR0037':'旧筛查的 7/8 细胞系名称出现，未确认同图。'})
r=r.set_index('数据集').loc[list(d)].reset_index()
scope=r[['数据集','发布任务或研究用途','发布来源']].copy()
scope.insert(1,'状态',['已测 · 发布目录']*2+['已测 · 作者指定','已测 · 作者默认示例']+['未测 · 缺可复现划分']*15)
scope.insert(3,'划分依据或未测原因',scope['数据集'].map(d))
scope.insert(4,'预训练池抽查',scope['数据集'].map(risk))
scope['核对链接']=scope['数据集'].map(links)
scope.to_csv(o/'scope19.csv',index=False,encoding='utf-8-sig')
summary=pd.read_csv(o/'summary.csv')
sel=['BBBC050_SEG','Spheroid_F1','FMD_PSNR','BioSR_PSNR']
main=summary.set_index('指标').loc[sel].reset_index()
main.insert(0,'任务',['三维细胞核实例分割','三维核中心检测','荧光去噪','宽场超分辨率'])
main.insert(2,'单位',['%','%','dB','dB'])
main['说明']=['11 个训练胚胎和 4 个测试胚胎','SH-SY5Y 发布划分含空间交叠','第 19 视野，另报混合测试包','作者示例编号，测试原始帧与预训练池有重合']
names={'official':'DINOv3-7B','ck24575':'BioPano ck24575','gpfm':'GPFM','hoptimus0':'H-optimus-0','uni':'UNI'}
pairs=pd.read_csv(src/'spheroid_pairs.csv')
assert pairs.test.nunique()==18 and pairs.identical_overlap_pixels.all()
for i in ['train','test']:pairs[i]=pairs[i].str.split('SH-SY5Y/').str[-1]
pairs.to_csv(o/'spatial_overlap.csv',index=False)
px=pd.read_csv(o/'BioSR_pixels.csv')
assert px.different.sum()==0 and len(px[['type','cell']].drop_duplicates())==17 and px.used_as_WF_component.sum()==14
matches=pd.read_csv(o/'source_matches.csv')
assert matches.query("split=='unknown'").group.str[-3:].astype(int).min()>50
matches.loc[matches.split=='unknown','split']='outside_1_50'
matches.to_csv(o/'source_matches.csv',index=False)
tables={'四项结果':main,'19项核对':scope,'全部指标':summary}
for s,f in [('12模型','all_models'),('BioSR分结构','BioSR_structures'),('FMD分条件','FMD_conditions'),('BioSR原始帧','BioSR_pixels'),('Spheroid空间交叠','spatial_overlap'),('预训练抽样','source_matches'),('划分明细','splits'),('作者代码','references')]:
 tables[s]=pd.read_csv(o/(f+'.csv'))
book=o/'native19.xlsx'
with pd.ExcelWriter(book,engine='openpyxl') as writer:
 for tab,t in tables.items():
  t=t.copy()
  for c in ['FM11 最强模型','model']:
   if c in t:t[c]=t[c].replace(names)
  t.to_excel(writer,sheet_name=tab,index=False)
  ws=writer.sheets[tab];ws.freeze_panes='B2';ws.auto_filter.ref=ws.dimensions;ws.sheet_view.showGridLines=False
  for j,c in enumerate(t,1):
   w=max([len(str(x).encode('gb18030')) for x in [c,*t[c].head(75)]])
   ws.column_dimensions[get_column_letter(j)].width=min(66,max(14,w+4)) if c not in ['发布来源','核对链接','url'] else 26
  for i,row in enumerate(ws.rows,1):
   ws.row_dimensions[i].height=32 if i==1 else (70 if tab=='19项核对' else 29 if tab=='四项结果' else 21)
   for a in row:
    url=str(a.value).startswith('https://')
    if url:a.hyperlink=a.value;a.value='打开来源 ↗'
    a.font=Font(name='Arial',size=10,bold=i==1 or tab=='四项结果',color=('FFFFFF' if i==1 else '106CA7' if url else '143746'))
    a.fill=PatternFill('solid',fgColor=('164B60' if i==1 else 'D9F2E9' if 'BioPano' in str(row[0].value) or tab=='四项结果' else 'F0F6FA' if i%2==0 else 'FFFFFF'))
    a.alignment=Alignment(vertical='center',wrap_text=(tab in ['19项核对','四项结果'] or i==1))
    if isinstance(a.value,float):a.number_format='0.0000'
wb=openpyxl.load_workbook(book,read_only=True)
assert all(wb[t].max_row==len(a)+1 for t,a in tables.items())
wb.close()
print('workbook',book.stat().st_size)

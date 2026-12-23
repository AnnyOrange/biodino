"""Assemble the two pilot sequences, then the locked external tests as they arrive."""
from pathlib import Path
from paired import differences
import csv,os,statistics
from prepare import ROOT,PILOT
from prepare_external import domains

OUT=ROOT/'results'
REPORT=Path('outputs/00_reports/biopano_ctc_scope_20261221')
NAMES={'official':'官方 DINOv3-7B','geometry':'纯几何','ck21503':'BioPano ck21503',
       'ck24575':'E4880 ck24575','ck26383':'E4880 ck26383'}
def read(file):
    with file.open() as f:
        return list(csv.DictReader(f))


def load(tag):
    x=OUT/f'{tag}_02.csv'
    y=OUT/f'rerank_{tag}_02.csv'
    if not x.exists() or not y.exists():
        return []
    return [dict(method=label,**r) for label,path in [('add',x),('rank',y)] for r in read(path)]


def save(path,rows):
    tmp=path.with_suffix('.tmp'+str(os.getpid()))
    with tmp.open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def main():
    os.umask(0o022)
    header=['# BioPano 冻结特征细胞链接实验','',
        '本地探索性比较，分数乘以 100，越高越好。固定官方 ERR_SEG，逐帧重编号，评估跨帧链接、延续和分裂。未训练跟踪解码器。','',
        '## 选参和评价','',
        '- 仅在 DIC-C2DH-HeLa 和 Fluo-N2DL-HeLa 的 01 序列选参。两组 02 为试验组，其他 14 个可用数据集的 02 为扩展组，扩展组不参与选参。主指标为各数据集等权平均的本地 LNK。',
        '- 先在 81 组几何参数中选定一套。冻结的三个 7B 各比较第 20、30、40 层，原始或中心化的余弦距离，以及 6 档外观权重。每种方案每个模型均有 36 个组合。开发集并列时按预定网格顺序取第一项。独立选参仅在外观参数上分别优化。',
        '- 共用参数按官方模型 50%、两个 BioPano 检查点各 25% 的 01 成绩选择。ck26383 在最终权重可用后补测，不改变已有共享参数。',
        '- 主方案直接将外观差异加到几何代价上，选中第 30 层中心化特征，权重 0.05。看到 01 上的纯几何基线更强后，在 02 评分前追加候选重排序，选中同层中心化特征，权重 1.6。后者只在可行候选间计算相对差异。两套方案均保留。','',
        '每个表格列出本地链接分、可观测边 F1、完整轨迹 CT、轨迹片段 TF、生物学分 BIO 和综合分 OP。BIO 使用 2 帧分裂容差。OP 为 LNK 和 BIO 的均值。最后一列为各数据集 LNK 相对同方案官方 7B 的胜、平、负次数。','']
    detail=load('pilot')+load('ck26383')
    assert len(detail) in (26,34)
    extra=[]
    for tag in ['extra9','extrabf','extra3d']:
        extra.extend(load(tag))
    late=load('ck26383external')
    extra.extend(late)
    paired=[]
    scores=[]
    def section(title,ds,rows,models):
        assert len(ds)==len(set(ds))
        header.extend(['## '+title,'', '、'.join(ds),''])
        def block(meth,protocol,model):
            part={r['domain']:r for r in rows if r['method']==meth and r['protocol']==protocol and r['model']==model}
            assert set(part)==set(ds),(meth,protocol,model,set(ds)-set(part))
            return [part[d] for d in ds]
        for meth,mname in [('add','直接加权'),('rank','候选重排序')]:
            header.extend(['### '+mname,'','| 参数 | 模型 | LNK | F1 | CT | TF | BIO | OP | 胜/平/负 |',
                           '|---|---|---:|---:|---:|---:|---:|---:|---:|'])
            for mode,label in [('geometry','基线'),('shared','共用'),('individual','独立')]:
                for m in (['geometry'] if mode=='geometry' else models):
                    use='add' if mode=='geometry' else meth
                    rr=block(use,mode,m)
                    metrics={k:statistics.mean(float(r[k]) for r in rr) for k in
                             ['LNK_local','observed_link_F1','CT','TF','BIO2_local','OP_CLB2_local']}
                    counts='—'
                    if m not in ['geometry','official']:
                        off=block(use,mode,'official')
                        if len(ds)>2:
                            for label0,ref in [('official',off),('geometry',block('add','geometry','geometry'))]:
                                paired.append(differences(meth,mode,title,label0,m,rr,ref))
                        delta=[float(r['LNK_local'])-float(q['LNK_local']) for r,q in zip(rr,off)]
                        counts='/'.join(map(str,[sum(t>0 for t in delta),sum(t==0 for t in delta),sum(t<0 for t in delta)]))
                    scores.append(dict(scope=title,n=len(ds),method=meth,protocol=mode,model=m,**metrics,win_tie_loss=counts))
                    header.append('| '+' | '.join([label,NAMES[m]]+[f'{v*100:.4f}' for v in metrics.values()]+[counts])+' |')
            header.append('')
    base=['official','ck21503','ck24575']
    section('两组 HeLa 试验',PILOT,detail,base+(['ck26383'] if len(detail)>26 else []))
    done=[d for d in domains if any(r['domain']==d for r in extra)]
    if len(done)==len(domains):
        extended=base+(['ck26383'] if late else [])
        section('独立扩展组',done,extra,extended)
        section('全部 16 个数据集',PILOT+done,[r for r in detail+extra if r['model']=='geometry' or r['model'] in extended],extended)
    else:
        header+=['## 扩展测试进度','',f'已有 {len(done)}/14 个数据集完成两套评价。全部齐后计算扩展组和全体均分。','']
    if paired:
        save(REPORT/'linking_paired.csv',paired)
        header+=['## 平均差的稳定性','',
                 '下表为共用参数下相对官方 DINOv3-7B 的本地 LNK 差值，单位为百分点。按数据集配对抽样 20,000 次，给出均值差的 2.5% 和 97.5% 分位数。逐一去掉一个数据集后重算平均差，展示最小值和最大值。结果只描述这些数据集上的波动，不代表独立患者或重复训练的不确定性。','',
                 '| 数据 | 方案 | 模型 | 平均差 | 重采样区间 | 去掉任一数据集后的范围 |',
                 '|---|---|---|---:|---:|---:|']
        for entry in paired:
            if entry['protocol']!='shared' or entry['comparator']!='official':
                continue
            label='直接加权' if entry['method']=='add' else '候选重排序'
            header.append('| {} | {} | {} | {:+.4f} | [{:+.4f}, {:+.4f}] | [{:+.4f}, {:+.4f}] |'.format(
              entry['scope'],label,NAMES[entry['model']],entry['mean_delta_pp'],entry['bootstrap_low_pp'],
              entry['bootstrap_high_pp'],entry['leave_one_out_min_pp'],entry['leave_one_out_max_pp']))
        header.append('')
    header+=['## 解释范围','',
      '- [CTC Cell Linking Benchmark 协议](https://public.celltrackingchallenge.net/documents/Cell%20Linking%20Benchmark.pdf)规定使用不完整实例掩码。这里使用公开训练序列和本地计分，不能当作官方盲测或端到端分割追踪成绩。原有 CTC 评估独立保留。',
      '- 本地 LNK 对参考轨迹裁剪不可见首尾。正确跨越同一轨迹缺帧的连接获得对应边数，错误桥接计一条多余边，不补画像素。此处理未与官方图同步程序逐例交叉验证。评分由本地 py-ctcmetrics 计算 LNK、CT、TF、BC 和 CCA，BIO 对适用项平均。',
      '- 所有模型均使用自身训练时的归一化、FP32 权重和 BF16 自动混合精度。逐帧 1%–99% 强度裁剪，长边 512，按原掩码在各图块的面积加权。三维图像使用最大强度投影，特征按体素贡献加权，几何保留三维质心及体积重叠。外观距离尺度来自当前未标注序列的候选对中位数，属于离线处理。',
      '- 每组只有一条公开 02 序列。少数链接的变化就可能影响排名。需要同时看基线、逐数据集差异和扩展组，不能据此推断普遍最优。','',
      '逐数据集明细见同目录 `linking_02.csv`，原始分数范围为 0 至 1。完整网格、两份锁定文件、输入摘要和预测轨迹见 `outputs/02_eval_runs/ctc_linking_20261221/results/`。']
    save(REPORT/'linking_02.csv',detail+extra)
    save(REPORT/'linking_summary.csv',scores)
    tmp=REPORT/('LINKING.md.tmp'+str(os.getpid()))
    tmp.write_text('\n'.join(header)+'\n')
    tmp.replace(REPORT/'LINKING.md')
    print(len(detail),len(extra),'score rows',flush=True)


if __name__=='__main__':
    main()

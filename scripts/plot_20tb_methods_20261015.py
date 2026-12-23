#!/usr/bin/env python3
"""20TB method comparison (2026-10-15).

Every bar is a PAIRED difference measured with ONE evaluator against its own matched control:
  data-mix / CLS / resampling arms : vs the original no-GRAM 20TB trunk at the SAME checkpoint (route2 v4 campaign evaluator)
  cooldown control                 : vs the trunk's last 5 points 72711-74663 (fleet worker, same evaluator re-run on the trunk)
  distillation arms                : vs the cooldown control at the SAME step (fleet worker)
Units: percentage points (pp) = 100 x absolute score difference. Dots = individual datasets.
Outputs: fig_20tb_methods_20261015.{png,svg}, fig_20tb_distill_trajectory_20261015.{png,svg}, data CSVs.
"""
import csv, collections, statistics as st
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as _fm
_fm.fontManager.addfont("/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf")

ROOT = Path("/mnt/huawei_deepcad/dinov3")
REP = ROOT / "outputs/00_reports/hs0_hs6_1tb_5tb_fm14_20260924"
OUT = ROOT / "outputs/00_reports/scaling_law/scaling_plateau_cooldown_20261013"
FAMS = ["classification", "regression", "retrieval", "clustering", "segmentation", "detection"]
FAM_ZH = {"classification": "分类 (balanced acc)", "regression": "回归 (R²)", "retrieval": "检索 (recall@1)",
          "clustering": "聚类 (NMI)", "segmentation": "分割 (mDice)", "detection": "检测 (patch F1)"}
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
COL = {"data": "#2a78d6", "cls": "#eb6834", "sched": "#1baf7a", "distill": "#6250d6"}
plt.rcParams.update({"font.family": ["Droid Sans Fallback", "DejaVu Sans"], "font.size": 9,
                     "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "figure.facecolor": SURF, "axes.facecolor": SURF, "axes.unicode_minus": False})

def campaign_deltas(files, method):
    """-> {(fam, ds): [delta_pp over checkpoints]} for one method arm vs noGRAM20tb at the same checkpoint."""
    per = collections.defaultdict(lambda: collections.defaultdict(list))  # (fam,ds) -> ck -> [strata deltas]
    for f in files:
        for r in csv.DictReader(open(f)):
            if r["method_arm"] != method or r["baseline_arm"] != "noGRAM20tb" or r.get("status", "VALID_COMPLETE") != "VALID_COMPLETE":
                continue
            fam, ds, m = r["family"], r["dataset"], r["metric"]
            try: d = float(r["delta"])
            except ValueError: continue
            if m == "r2": key = ("regression", ds)
            elif fam == "classification" and m == ("macro_auc" if ds == "chestmnist" else "balanced_accuracy"): key = ("classification", ds)
            elif fam == "retrieval" and m == "recall_at_1": key = ("retrieval", ds)
            elif fam == "retrieval" and m == "nmi": key = ("clustering", ds)
            elif fam == "detection_proxy" and m == "test_patch_f1": key = ("detection", ds); d /= 100.0
            else: continue
            per[key][r["checkpoint"]].append(100.0 * d)
    out = {}
    for key, cks in per.items():
        out[key] = [st.mean(v) for v in cks.values()]
    return out, sorted({ck for cks in per.values() for ck in cks}, key=int)

def paired_campaign_deltas(camp, method, baseline="noGRAM20tb"):
    """cls_slow2 vs noGRAM inside v2_20tb_paired_20261006 (one evaluator, same checkpoints)."""
    import glob, json as _json
    C = ROOT / "outputs/02_eval_runs" / camp / "cells"
    vals = collections.defaultdict(dict)  # (arm, ck) -> {(fam,ds): value}
    for d in glob.glob(str(C / "*")):
        name = Path(d).name
        try: model, fam, ds = name.split("__")[:3]
        except ValueError: continue
        arm, ck = model.rsplit("_ck", 1)
        if arm not in (method, baseline): continue
        if fam == "segmentation":
            r = [ _json.load(open(f))["test"]["mDice"] for f in glob.glob(d + "/results/*/budget20/seed*/*/*/results.json")]
            if r: vals[(arm, ck)].setdefault(("segmentation", ds), []).append(st.mean(r))
            continue
        f = Path(d) / "component_result.json"
        if not f.exists(): continue
        j = _json.load(open(f))
        if fam == "classification":
            m = "macro_auc" if ds == "chestmnist" else "balanced_accuracy"
            if m in j: vals[(arm, ck)][("classification", ds)] = j[m]
        elif fam == "regression":
            m = "compound_mean_r2" if "compound_mean_r2" in j else "r2"
            if m in j: vals[(arm, ck)][("regression", ds)] = j[m]
        elif fam == "retrieval":
            if "recall_at_1" in j: vals[(arm, ck)][("retrieval", ds)] = j["recall_at_1"]
            if "nmi" in j: vals[(arm, ck)][("clustering", ds)] = j["nmi"]
    for k, v in vals.items():
        for kk, x in list(v.items()):
            if isinstance(x, list): v[kk] = st.mean(x)
    out = collections.defaultdict(list); cks = []
    for (arm, ck), v in vals.items():
        if arm != method or (baseline, ck) not in vals: continue
        b = vals[(baseline, ck)]; cks.append(int(ck))
        for k, x in v.items():
            if k in b: out[k].append(100.0 * (x - b[k]))
    return out, sorted(set(cks))

def fleet_scores():
    rows = list(csv.DictReader(open(OUT / "early_scores_nonseg.csv")))
    d = collections.defaultdict(dict)  # (arm, ck) -> {(fam,ds): delta vs trunk}
    for r in rows: d[(r["arm"].split(" [")[0], int(r["checkpoint"]))][(r["family"], r["dataset"])] = float(r["delta_pp"])
    return d

def vs_control(fs, arm, ck):
    a, c = fs.get((arm, ck), {}), fs.get(("20tb_cooldown", ck), {})
    return {k: [a[k] - c[k]] for k in a if k in c}

def summarize(name, group, deltas, note):
    fam = {}
    for f in FAMS:
        vals = [st.mean(v) for (ff, ds), v in deltas.items() if ff == f]
        fam[f] = (st.mean(vals) if vals else None, vals)
    return dict(name=name, group=group, fam=fam, note=note)

def main():
    rc = REP / "20tb_resampling_cls_v4_20261012"; rt = REP / "20tb_route2_all_checkpoints_v4_20261012"
    arms = []
    d, cks = campaign_deltas([rt / "paired_deltas_vs_nogram.csv", rt / "full_v4_extension_deltas_vs_nogram.csv"], "route2_boundary20tb")
    arms.append(summarize("boundary 采样 run\n(3090-qi, 到 45383 步)", "data", d, f"vs 原采样 run 同步数, {len(cks)} 点 {cks[0]}–{cks[-1]}"))
    d, cks = campaign_deltas([rc / "paired_deltas_vs_nogram.csv", rc / "full_v4_extension_deltas_vs_nogram.csv"], "resampling_only_20tb")
    arms.append(summarize("重采样", "data", d, f"vs 原 20TB 同步数, 点 {','.join(cks)}"))
    d, cks = campaign_deltas([rc / "paired_deltas_vs_nogram.csv", rc / "full_v4_extension_deltas_vs_nogram.csv"], "fixed_cls_w1_20tb")
    arms.append(summarize("CLS 锚点 w=1", "cls", d, f"vs 原 20TB 同步数, 点 {','.join(cks)}"))
    d, cks = paired_campaign_deltas("v2_20tb_paired_20261006", "cls_slow2_20tb")
    arms.append(summarize("CLS EMA 锚点\n(cls_slow2, 36111 分叉)", "cls", d, f"vs 原采样 run 同步数, {len(cks)} 点 {cks[0]}–{cks[-1]}"))
    fs = fleet_scores()
    arms.append(summarize("退火 (到 76127)", "sched", {k: [v] for k, v in fs[("20tb_cooldown", 76127)].items()}, "vs trunk 72711–74663"))
    arms.append(summarize("退火 (终点 79543)", "sched", {k: [v] for k, v in fs[("20tb_cooldown", 79543)].items()}, "vs trunk 72711–74663"))
    for arm, lab, ck in (("20tb_distill_lw2", "蒸馏 lw2", 76127), ("20tb_distill_lw2_rebal", "蒸馏 lw2+重平衡", 76127),
                         ("20tb_distill_lw5", "蒸馏 lw5", 76127), ("20tb_distill_lw2", "蒸馏 lw2", 79543),
                         ("20tb_selfread", "自读出对齐", 76127)):
        if (arm, ck) in fs:
            arms.append(summarize(f"{lab}\n({ck})", "distill", vs_control(fs, arm, ck), f"vs 退火对照同步数 {ck}"))

    with open(OUT / "fig_20tb_methods_20261015.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["arm", "group", "family", "mean_delta_pp", "n_datasets", "baseline"])
        for a in arms:
            for f in FAMS:
                m, vals = a["fam"][f]; w.writerow([a["name"].replace("\n", " "), a["group"], f, "" if m is None else round(m, 3), len(vals), a["note"]])

    fig, axes = plt.subplots(2, 3, figsize=(15, 8.2), sharex=True)
    x = list(range(len(arms)))
    for ax, f in zip(axes.flat, FAMS):
        ax.axhline(0, color=INK2, lw=0.8, zorder=1)
        ax.grid(axis="y", color=GRID, lw=0.6, zorder=0)
        for i, a in enumerate(arms):
            m, vals = a["fam"][f]
            if m is None:
                ax.text(i, 0, "未评", ha="center", va="bottom", fontsize=7, color=INK2); continue
            ax.bar(i, m, width=0.62, color=COL[a["group"]], zorder=2, edgecolor=SURF, linewidth=2)
            ax.scatter([i] * len(vals), vals, s=9, color=INK, alpha=0.35, zorder=3, linewidths=0)
            ax.annotate(f"{m:+.2f}\n(n={len(vals)})", (i, m), xytext=(0, 3 if m >= 0 else -3), textcoords="offset points",
                        ha="center", va="bottom" if m >= 0 else "top", fontsize=7, color=INK)
        ax.set_title(FAM_ZH[f], loc="left", fontsize=10, color=INK)
        ax.set_ylabel("Δ (pp)")
        for s in ("top", "right"): ax.spines[s].set_visible(False)
        lo = min([min(v[1]) for v in (a["fam"][f] for a in arms) if v[1]] + [-1]); hi = max([max(v[1]) for v in (a["fam"][f] for a in arms) if v[1]] + [1])
        pad = 0.15 * (hi - lo); ax.set_ylim(max(lo - pad, -15), min(hi + pad, 15))
    for ax in axes[1]:
        ax.set_xticks(x); ax.set_xticklabels([a["name"] for a in arms], rotation=35, ha="right", fontsize=8)
    handles = [plt.Rectangle((0, 0), 1, 1, color=COL[g]) for g in ("data", "cls", "sched", "distill")]
    fig.legend(handles, ["数据配比 (vs 原 20TB 同步数)", "CLS 锚点 (vs 原 20TB 同步数)", "退火 (vs trunk 末 5 点)", "蒸馏 (vs 退火对照同步数)"],
               loc="upper center", ncol=4, frameon=False, fontsize=9, bbox_to_anchor=(0.5, 0.995))
    fig.suptitle("20TB 各方法的配对效应：每根柱 = 同一评测器下、相对自身对照的平均差（点 = 单个数据集；|Δ|>15 的点被裁到坐标边界）", y=0.955, fontsize=10, color=INK2)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    for ext in ("png", "svg"): fig.savefig(f"/tmp/fig_20tb_methods_20261015.{ext}", dpi=170)

    # trajectory: delta vs trunk ref along the cooldown window, family means over datasets present in every arm-point
    series = [("20tb_cooldown", "只退火", COL["sched"], "-"), ("20tb_distill_lw2_rebal", "蒸馏 lw2+重平衡", COL["distill"], "--"),
              ("20tb_distill_lw5", "蒸馏 lw5", COL["distill"], "-"), ("20tb_distill_lw2", "蒸馏 lw2 (本机)", COL["data"], "-")]
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.6), sharex=True)
    for ax, f in zip(axes, ["classification", "segmentation", "detection", "regression"]):
        ax.axhline(0, color=INK2, lw=0.8); ax.grid(axis="y", color=GRID, lw=0.6)
        for arm, lab, c, ls in series:
            pts = sorted(ck for (a, ck) in fs if a == arm)
            xs, ys = [], []
            for ck in pts:
                vals = [v for (ff, ds), v in fs[(arm, ck)].items() if ff == f]
                if len(vals) >= (20 if f == "classification" else 2): xs.append(ck); ys.append(st.mean(vals))
            if xs:
                ax.plot(xs, ys, ls, color=c, lw=2, marker="o", ms=5, label=lab)
                ax.annotate(f"{ys[-1]:+.2f}", (xs[-1], ys[-1]), xytext=(4, 0), textcoords="offset points", fontsize=7, color=INK, va="center")
        ax.set_title(FAM_ZH[f], loc="left", fontsize=10, color=INK); ax.set_xlabel("优化步数（退火窗口 74664–79543）")
        for s in ("top", "right"): ax.spines[s].set_visible(False)
    axes[0].set_ylabel("Δ vs trunk 末 5 点 (pp)")
    hs = [plt.Line2D([], [], color=c, ls=ls, lw=2, marker="o", ms=5) for _, _, c, ls in series]
    fig.legend(hs, [lab for _, lab, _, _ in series], loc="upper center", ncol=4, frameon=False, fontsize=9, bbox_to_anchor=(0.5, 0.99))
    fig.suptitle("退火窗口内各臂随步数的变化（同一评测器，相对 trunk 72711–74663 均值；本机 lw2 目前只评了 75151 的部分格）", fontsize=10, color=INK2, y=0.89)
    fig.tight_layout(rect=(0, 0, 1, 0.84))
    for ext in ("png", "svg"): fig.savefig(f"/tmp/fig_20tb_distill_trajectory_20261015.{ext}", dpi=170)
    for a in arms:
        print(a["name"].replace("\n", " "), "|", a["note"], "|", "  ".join(f"{f[:5]} {a['fam'][f][0]:+.2f}(n={len(a['fam'][f][1])})" if a["fam"][f][0] is not None else f"{f[:5]} —" for f in FAMS))

if __name__ == "__main__":
    main()
